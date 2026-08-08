# Monocular Visual SLAM that works with Pre-built Point Cloud Maps using Point and Line Features

This repository contains the implementation and EuRoC reproduction pipeline accompanying our PIDM4HCPS 2026 paper. The system combines monocular point-line visual SLAM with a pre-built dense point-cloud map: structural 3D line segments are extracted offline, associated with 2D image lines, and used by a Perspective-n-Line (PnL) solver to estimate absolute camera poses. A fixed Sim(3) alignment then recovers metric scale and expresses the visual SLAM trajectory in the dense-map coordinate frame.

![System pipeline](docs/images/pipeline.svg)

## Abstract

In this paper, we propose an enhanced monocular visual SLAM system based on point and line features, capable of performing absolute localization within pre-built dense point cloud maps. Addressing the challenge of utilizing heterogeneous dense maps for visual localization, we extract 3D structural line segments from the point clouds to serve as map elements, using 2D image lines as a bridge for data association. By leveraging a Perspective-n-Line (PnL) solver, we estimate the absolute camera pose and recover the metric scale, ensuring consistent alignment between the visual SLAM system and the dense map coordinate frame. This approach enables robust absolute localization on maps derived from dense point clouds using only a monocular camera, while preserving the versatility of the visual SLAM pipeline. Experimental results on the EuRoC dataset demonstrate that our proposed system achieves significant improvements over baselines and successfully facilitates monocular operation within dense point cloud environments.

## Method overview

The online system detects point and line features in monocular images. During initialization, LSD image lines are matched against the projected 3D line map and Ceres refines the absolute PnL pose. Corresponding PnL and monocular-SLAM poses are accumulated to estimate a Sim(3) transformation; subsequent SLAM poses are then recovered in the dense point-cloud frame.

![Dense point cloud and extracted 3D line segments](docs/images/dense-point-cloud-and-3d-lines.png)

The left panel above is the dense point cloud used to create the map; the right panel shows its offline-extracted structural line segments. The following figure shows recovered SLAM poses and the PnL samples used for alignment.

![Global alignment and PnL poses](docs/images/global-alignment.png)

## Installation

The dependency baseline follows the [official stella_vslam 0.3.11 common installation instructions](https://stella-cv.readthedocs.io/en/0.3.11/installation.html#common-installation-instructions): Eigen 3.3 or newer, g2o with SuiteSparse, the stella-cv FBoW variant, yaml-cpp 0.6 or newer, and OpenCV 3.3.1 or newer. This fork additionally uses Ceres for PnL optimization and requires a C++17-capable compiler. The default runner uses the officially tested Pangolin commit `eab3d34`; the adapted PangolinViewer source, including point-line map visualization, is kept in `src/pangolin_viewer/` and built with this repository.

The following configuration was validated on Ubuntu 22.04 with GCC 11.4, CMake 3.22, OpenCV 4.5.4, and Python 3.10. No Conda environment is used.

Install the Ubuntu prerequisites:

```bash
sudo apt update
sudo apt install -y \
  build-essential pkg-config cmake git wget curl unzip \
  libatlas-base-dev libsuitesparse-dev libeigen3-dev \
  libyaml-cpp-dev libopencv-dev libgtk-3-dev libglew-dev libgl1-mesa-dev \
  ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev libtbb-dev \
  gfortran binutils-dev libgflags-dev libgoogle-glog-dev \
  sqlite3 libsqlite3-dev python3-venv python3-pip
```

Clone and build:

```bash
git clone --recursive https://github.com/isri-aist/stella_pl_vslam.git
cd stella_pl_vslam
./setup.sh
```

`setup.sh` performs a reproducible local installation:

- creates `.venv/` and installs the pinned packages in `requirements.txt`;
- installs Ceres 2.0, the repository FBoW source, g2o commit `ed40a5b`, and Pangolin commit `eab3d34` under `build/deps/`;
- compiles the in-tree `src/pangolin_viewer/` implementation together with the SLAM executable;
- configures and builds the executable at `build/main/run_euroc_slam_with_line`.

All generated C++ dependencies and build artifacts remain below the single top-level `build/` directory. The script does not install them into `/usr/local`.

To verify the Python environment:

```bash
.venv/bin/python -c "import cv2, numpy, open3d, scipy; print(cv2.__version__)"
```

## Data and released results

The reproduction bundle will be distributed as a compressed `results/` directory:

**Google Drive:** _link to be added_

Extract it in the repository root so that the resulting layout is:

```text
results/
├── data/
│   ├── euroc/<sequence>/mav0/
│   ├── ground_truth/<sequence>.txt
│   ├── line_maps/<sequence>/line_3d.txt
│   └── orb_vocab.fbow
├── gts/                 # visualization-ready GT, point clouds, and line maps
├── runs/                # saved ./run.sh results
└── scaled_trajs/        # released/canonical recovered trajectories and evaluations
```

The bundle covers these six monocular EuRoC sequences:

```text
V1_01_easy  V1_02_medium  V1_03_difficult
V2_01_easy  V2_02_medium  V2_03_difficult
```

### Differences from the original EuRoC sequences

The PNG images are retained in full. For three sequences, only `mav0/cam0/data.csv` was shortened so the runner skips a stationary or low-baseline prefix. The other camera, IMU, calibration, and ground-truth files remain in the EuRoC layout. The bundle also adds the dense point cloud, extracted 3D line map, converted TUM ground truth, FBoW vocabulary, and released trajectories required by this project.

| Sequence | Original cam0 frames | Frames listed in bundled CSV | Skipped prefix | Default run limit |
| --- | ---: | ---: | ---: | ---: |
| `V1_01_easy` | 2912 | 2712 | 200 frames / 10.0 s | all listed frames |
| `V1_02_medium` | 1710 | 1600 | 110 frames / 5.5 s | all listed frames |
| `V1_03_difficult` | 2149 | 2149 | none | all listed frames |
| `V2_01_easy` | 2280 | 2280 | none | all listed frames |
| `V2_02_medium` | 2348 | 2268 | 80 frames / 4.0 s | all listed frames |
| `V2_03_difficult` | 1922 | 1922 | none | first 700 frames |

The system also selects a motion-excited ground-truth camera pose as the initial PnL prior. This is separate from CSV trimming: monocular SLAM does not export poses before it initializes, so an output trajectory can contain fewer poses than the number of input images even when no images were removed.

## Running

Run one of the six predefined profiles:

```bash
./run.sh V2_01_easy
```

![EuRoC monocular SLAM and trajectory evaluation](docs/images/euroc-monocular-result.png)

This opens the Pangolin map and frame interface by default. It requires an X11 display (`DISPLAY` must be set). The map window displays point landmarks, keyframes, graph edges, and mapped 3D line landmarks; the frame window displays live point/line tracking. The Pangolin viewer closes automatically after the final frame so trajectory recovery and evaluation can continue. When evaluation finishes, `run.sh` opens the newly recovered trajectory, GT, dense cloud, and 3D line map in Open3D.

By default, new runs are written to `results/runs/<sequence>/`; the released files under `results/scaled_trajs/` are not overwritten. Each profile configures its tested PnL start policy, alignment/recovery sample counts, loop-closure policy, and frame limit.

A short end-to-end check can be run with:

```bash
MAX_FRAMES=250 ./run.sh V2_01_easy
```

Run all paper sequences:

```bash
for sequence in \
  V1_01_easy V1_02_medium V1_03_difficult \
  V2_01_easy V2_02_medium V2_03_difficult; do
  ./run.sh "$sequence"
done
```

Useful overrides include:

```bash
RESULT_ROOT=/path/to/output ./run.sh V2_01_easy
MAX_FRAMES=500 SAVE_OVERLAYS=1 ./run.sh V2_01_easy
BUILD_JOBS=2 ./run.sh V2_01_easy
```

### Visualization while running

Pangolin is enabled by default:

```bash
./run.sh V2_01_easy
```

The left-side Pangolin menu includes `Show Lines`, enabled by default whenever line tracking is active. It toggles the purple 3D line landmarks independently of `Show Landmarks`, which controls the point map. `Show image` controls the separate live frame window; its tracked line segments are rendered by the frame publisher.


Set `AUTO_TERM=0` to keep the window open after the final frame; close it manually to let recovery and evaluation continue. Set `NO_SLEEP=0` for timestamp-paced visualization:

```bash
AUTO_TERM=0 NO_SLEEP=0 ./run.sh V2_01_easy
```

For a server or SSH session without X11, explicitly disable the GUI:

```bash
DISABLE_GUI=1 ./run.sh V2_01_easy
```

To save additional 2D–3D line-projection overlays while Pangolin is running:

```bash
SAVE_OVERLAYS=1 ./run.sh V2_01_easy
```

The images are written continuously to `results/runs/<sequence>/line_overlays/`. To replay at the dataset timestamps while generating them, set `NO_SLEEP=0`; use `MAX_FRAMES` for a short visual check:

```bash
SAVE_OVERLAYS=1 NO_SLEEP=0 MAX_FRAMES=250 ./run.sh V2_01_easy
```

| Parameter | Default | Effect |
| --- | --- | --- |
| `DISABLE_GUI` | `0` | Set to `1` to disable Pangolin for a headless run. |
| `AUTO_TERM` | `1` | Set to `0` to keep Pangolin open after the final frame; close it manually to continue post-processing. |
| `VISUALIZE_AFTER_RUN` | `1` | Set to `0` to skip the final Open3D visualization. |
| `SAVE_OVERLAYS` | `0` | Set to `1` to save 2D image lines, projected 3D map lines, matches, and PnL pose overlays during the run. |
| `NO_SLEEP` | sequence profile | Set to `0` for timestamp-paced playback or `1` for maximum-speed processing. |
| `MAX_FRAMES` | sequence profile | Limit the run for a short visualization check; `0` processes all listed frames. |
| `RESULT_ROOT` | `results/runs` | Change where the run and its `line_overlays/` directory are saved. |

Pangolin visualizes the live SLAM frame and map. The optional overlays are saved images. The interactive Open3D result view now opens automatically after a successful run. To open a released result manually, use `./visualize.sh <sequence>`.

The main outputs are:

| File | Description |
| --- | --- |
| `frame_trajectory.txt` | raw monocular SLAM frame trajectory |
| `abs_trajectory_LiDAR_pnl.txt` | successful metric PnL poses |
| `abs_trajectory_LiDAR_aligned_online.txt` | online Sim(3)-aligned trajectory, when available |
| `abs_trajectory_LiDAR_aligned.txt` | final recovered trajectory in the dense-map/LiDAR frame |
| `global_recovery.json` | selected alignment window and scale diagnostics |
| `evaluation/evaluation.md` | synchronized PnL and recovered-trajectory evaluation |

Visualize a released trajectory, ground truth, dense cloud, and 3D line map with Open3D:

```bash
./visualize.sh V2_01_easy
```

This command requires a graphical display. To inspect the resolved input paths without opening a window, use `VISUALIZE_DRY_RUN=1 ./visualize.sh V2_01_easy`.

![EuRoC monocular SLAM and trajectory evaluation visualize](docs/images/image.png)





## Results

### APE RMSE on EuRoC

The table below reproduces Table 1 of the paper directly. The paper uses [evo](https://github.com/MichaelGrupp/evo) to align each monocular trajectory with ground truth and calculate translation APE RMSE; lower is better. Each table entry is the mean of ten independent runs for that sequence and method. It is not an average across the six sequences.

| Sequence | OpenVSLAM (m) | Structure PLP-SLAM (m) | StellaVSLAM (m) | Ours (m) |
| --- | ---: | ---: | ---: | ---: |
| `V1_01_easy` | 0.095 | 0.096 | 0.0343 | **0.0341** |
| `V1_02_medium` | 0.064 | 0.065 | 0.047 | **0.031** |
| `V1_03_difficult` | **0.069** | **0.069** | 0.102 | 0.081 |
| `V2_01_easy` | 0.063 | 0.059 | 0.0317 | **0.0224** |
| `V2_02_medium` | 0.064 | 0.057 | 0.0265 | **0.0252** |
| `V2_03_difficult` | 0.127 | 0.106 | 0.1216 | **0.087** |

### Absolute scale reported in the paper

The submitted paper reports the following PnL absolute scales. A dash indicates that the submitted version did not obtain a valid PnL scale for that sequence.

| Sequence | Paper absolute scale |
| --- | ---: |
| `V1_01_easy` | 0.945 |
| `V1_02_medium` | — |
| `V1_03_difficult` | — |
| `V2_01_easy` | 0.968 |
| `V2_02_medium` | 0.960 |
| `V2_03_difficult` | 0.921 |

### Current scale after post-submission optimization

We continued optimizing the system after the paper was submitted. The current scale is **Recovered-pose → GT alignment scale**: the Sim(3) scale multiplier obtained by aligning the latest saved recovered trajectory to GT for evaluation. Its target value is `1.0`. These values come only from the single latest saved result set under `results/scaled_trajs/`; they are not ten-run averages and are not applied back to the saved trajectories.

| Sequence | Recovered-pose → GT alignment scale |
| --- | ---: |
| `V1_01_easy` | 1.011384 |
| `V1_02_medium` | 1.005155 |
| `V1_03_difficult` | 1.009989 |
| `V2_01_easy` | 1.004656 |
| `V2_02_medium` | 1.003817 |
| `V2_03_difficult` | 1.002881 |

Print the published APE and scale tables and recompute the six current scales from the latest saved result set with one command:

```bash
./evaluate_results.sh
```

This command re-runs the scale evaluator for all six sequences and writes independent outputs to:

```text
evaluation_runs/
├── <sequence>/evaluation.json
├── <sequence>/evaluation.md
├── summary.csv
├── summary.json
└── summary.md
```

The released files under `results/scaled_trajs/` are read-only inputs and are not modified. A different destination can be selected with `./evaluate_results.sh --output-root /path/to/output`.

## Upstream relationship

This work uses [PeterFWS/Structure-PLP-SLAM](https://github.com/PeterFWS/Structure-PLP-SLAM) as the point-line SLAM reference and rebases/reimplements that functionality on [stella_vslam 0.3.11](https://github.com/stella-cv/stella_vslam/tree/0.3.11). Please also cite the relevant upstream projects when using this repository in academic work. Third-party components retain their own copyright and license notices.

## Citation

If this repository contributes to your research, please cite the current paper. The bibliographic record below is intentionally provisional and will be completed after publication:

```bibtex
@inproceedings{liu:hal-05667588,
  TITLE = {{Monocular Visual SLAM that works with Pre-built Point Cloud Maps using Point and Line Features}},
  AUTHOR = {Liu, Zenong and Caron, Guillaume and Kanehiro, Fumio},
  URL = {https://hal.science/hal-05667588},
  BOOKTITLE = {{Pattern Recognition. ICPR 2026 International Workshops and Challenges: Lyon, France, August 17--21, 2026, Proceedings, Part I}},
  ADDRESS = {Lyon, France},
  ORGANIZATION = {{IAPR}},
  PUBLISHER = {{Springer}},
  YEAR = {2026},
  MONTH = Aug,
  KEYWORDS = {Dense Point Cloud ; 3D Lines ; Point-Line Features ; Pre-built Map Localization ; Monocular Visual SLAM}
}
```

## License

This repository is released under the [GNU General Public License v3.0](LICENSE). See the upstream relationship above and the license notices shipped with third-party dependencies for their respective terms.
