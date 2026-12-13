# HIMAR

**HIMAR: Human-Informed Map Augmentation with Panoramic LiDAR Imaging for Enhanced Robotic Search-and-Rescue**

HIMAR is a robotic perception and map-augmentation framework for search-and-rescue scenarios. It uses panoramic LiDAR signal imagery and associated 3D point-cloud measurements to detect humans, estimate their absolute 3D bounding boxes, and augment robotic maps with human-level semantic information.

---

## Overview

Conventional camera-based perception can degrade in low-light, smoke-like, night-time, or visually challenging environments. HIMAR addresses this limitation by exploiting panoramic LiDAR signal images generated from active LiDAR returns together with the corresponding organized 3D point cloud. The framework is designed to support human-aware map augmentation for robotic search-and-rescue and other safety-critical field-robotics applications.

The system integrates:

- panoramic LiDAR signal-image preprocessing,
- 2D human RoI detection,
- RoI-conditioned 2D-to-3D support association,
- absolute 3D human bounding-box estimation,
- sensor-modality comparison and visualization tools,
- ROS 2 integration for robotic deployment.

---

## Key Contributions

- **Panoramic LiDAR imaging for human detection:** Uses LiDAR-derived signal images instead of conventional RGB imagery for illumination-independent perception.
- **RoI-conditioned 2D-to-3D association:** Links 2D human detections with corresponding local 3D point support from the LiDAR scan.
- **Absolute 3D human bounding-box estimation:** Trains a fused image/point-cloud model to estimate absolute axis-aligned 3D human bounding boxes.
- **Human-informed map augmentation:** Provides ROS 2-compatible components for integrating detected human locations into robotic mapping workflows.
- **Evaluation and visualization tools:** Includes scripts for 3D label visualization, sensor-modality comparison, dataset statistics, RoI generation, and inference analysis.

---

## Pipeline

```text
Panoramic LiDAR signal image + organized 3D point cloud
        ↓
Signal-image preprocessing
        ↓
2D human RoI detection
        ↓
RoI-conditioned 3D point support extraction
        ↓
Absolute 3D human AABox estimation
        ↓
Human-informed map augmentation / ROS 2 deployment
```

---

## Dataset and Trained Weights

The dataset and trained weight files are available at:

[Google Drive: HIMAR Dataset and Trained Weights](https://drive.google.com/drive/folders/1TjSBoYKJlfKW6LYp5LUuW4glemcBcMxY?usp=sharing)

After downloading, place or link the files using a structure similar to the layout below.

---

## Media and Demonstrations

- [Sensor Modality Comparison Demo](https://www.youtube.com/watch?v=COE3oOtfBzM): RGB, grayscale, and panoramic LiDAR signal-image comparison for human detection.
- [Gated SAHI Detection Demo](https://www.youtube.com/watch?v=3HpCohtvtbI): Gated SAHI-based human detection on panoramic LiDAR signal images for multi-person localization.
- [2D-to-3D Projection Demo](https://www.youtube.com/watch?v=Hgco81YtqPw): Panoramic LiDAR signal-image detections projected into 3D point-cloud space for human localization.

---

## Recommended Repository Layout

```text
HIMAR/
├── dataset/
│   └── training/
│       ├── image_2/        # panoramic LiDAR signal images or associated image frames
│       ├── velodyne/       # KITTI-style .bin point clouds
│       ├── label_2/        # KITTI-style 3D labels
│       └── label_2d/       # YOLO-format 2D labels, if available
├── weights/
│   └── best.pt             # trained 2D detector weights
├── ROI_pairs/
│   ├── manifest.jsonl      # RoI-instance manifest for AABox training
│   ├── roi_images/         # cropped RoI signal images
│   └── roi_points/         # RoI-conditioned 3D point supports
├── checkpoints/
│   └── aabox_residual.pt   # trained AABox estimation model
├── 3D_detector/            # ROS 2 package
└── scripts and utilities
```

The exact folder names can be changed, but the paths in the commands below must be updated accordingly.

---

## Installation

### 1. Create a Python environment

```bash
conda create -n himar3d python=3.10 -y
conda activate himar3d
```

### 2. Install system packages for OpenCV/Open3D visualization

```bash
sudo apt update
sudo apt install -y \
  libgl1-mesa-dri \
  libglx-mesa0 \
  libegl1 \
  mesa-utils \
  libglib2.0-0 \
  libxkbcommon-x11-0 \
  libxcb-xinerama0 \
  libxcb-cursor0 \
  libxcb-icccm4 \
  libxcb-image0 \
  libxcb-keysyms1 \
  libxcb-randr0 \
  libxcb-render-util0 \
  libxcb-shape0 \
  libxcb-xfixes0
```

### 3. Install Python dependencies

```bash
python -m pip install --upgrade pip setuptools wheel

python -m pip install \
  numpy \
  scipy \
  matplotlib \
  tqdm \
  pillow \
  pyyaml \
  opencv-python \
  open3d \
  ultralytics \
  sahi \
  torch \
  torchvision \
  torchaudio \
  --default-timeout=1000 \
  --retries 10
```

If OpenCV GUI functions such as `cv2.imshow()` fail, make sure `opencv-python-headless` is not installed:

```bash
python -m pip uninstall -y opencv-python-headless opencv-contrib-python-headless
python -m pip install --force-reinstall opencv-python
```

For Open3D rendering issues on Linux, the following environment variables may help:

```bash
export LIBGL_DRIVERS_PATH=/usr/lib/x86_64-linux-gnu/dri
export LIBGL_ALWAYS_SOFTWARE=1
export MESA_LOADER_DRIVER_OVERRIDE=swrast
export MESA_GL_VERSION_OVERRIDE=3.3
export MESA_GLSL_VERSION_OVERRIDE=330
```

---

## 3D Data Visualization

Visualize KITTI-style LiDAR point clouds with 3D human bounding-box labels.


```bash
python3 viz_kitti_3d_labels.py \
  --velodyne-dir /dataset/training/velodyne \
  --label-dir /dataset/training/label_2 \
  --range-m 50 \
  --per-box-color \
  --bg 1 1 1
```

If using the 2D + 3D visualization script:

```bash
python3 viz_kitti_3d_labels_with_2d.py \
  --velodyne-dir /dataset/training/velodyne \
  --label-dir /dataset/training/label_2 \
  --image-dir /dataset/training/image_2 \
  --label2d-dir /dataset/training/label_2d \
  --show-2d \
  --range-m 50 \
  --per-box-color \
  --autosave \
  --save-dir-3d vis_frames/3d \
  --save-dir-2d vis_frames/2d
```

---

## Sensor Modality Comparison

Compare detection behavior across RGB, grayscale, and panoramic LiDAR signal-image modalities.



```bash
python3 sensor_modality_comparison.py \
  --videos-dir videos \
  --weights-dir weights \
  --device cuda:0 \
  --imgsz 1024 \
  --conf 0.20 \
  --panel-w 1700 \
  --panel-h 300 \
  --save-video \
  --output sensor_modality_comparison.mp4
```

---

## Dataset Statistics

Generate dataset-level statistics for the selected split.

```bash
python3 dataset_statistics.py \
  --root /dataset \
  --outdir dataset_statistics \
  --split training \
  --subset-mode full
```

---

## 2D Real-Time Inference with SAHI On/Off

Run real-time or video-based 2D inference. SAHI can be enabled or disabled depending on the desired small-object detection behavior.



```bash
python3 inference_vid.py \
  --video video.mp4 \
  --weights /weights/best.pt \
  --device cuda:0 \
  --sahi off \
  --force-grayscale
```

---

## RoI Generation for 3D Model Training

Generate paired RoI image crops and RoI-conditioned 3D point supports for AABox model training.

```bash
python3 build_RoI_2d3d.py \
  --root ouster_dataset_pairs \
  --out /ROI_pairs \
  --weights /weights/best.pt \
  --class-id 0 \
  --conf 0.25 \
  --imgsz-h 128 \
  --imgsz-w 1024 \
  --use-z-gate \
  --z-min -1.2 \
  --z-max 2.5 \
  --save-vis
```

---

## RoI Pair Visualization

Inspect the generated RoI image/point-pair dataset before training the AABox estimation model.

```bash
python3 visualize_roi_pairs.py \
  --root /ROI_pairs \
  --q-low 3 \
  --q-high 97 \
  --z-filter-percentile 8
```

---

## 3D Measurement and Absolute Human Bounding-Box Estimation

Train the fused RoI image + RoI point-cloud model for absolute human AABox estimation.

```bash
python3 train_new_aabox.py \
  --data-root /ROI_pairs \
  --manifest /ROI_pairs/manifest.jsonl \
  --out-ckpt /checkpoints/aabox_residual.pt \
  --epochs 60 \
  --batch 16 \
  --lr 2e-4
```

The expected training data is a RoI-instance dataset generated from the 2D detector and LiDAR point-cloud support. Each manifest item should point to the corresponding RoI image and RoI point-support file.

---

## ROS 2 Execution

Build and run the ROS 2 package.

```bash
cd 3D_detector
colcon build
source install/setup.bash
ros2 run lidar_processing_pkg lidar_processing_node
```

If additional ROS 2 dependencies are missing, install them through `rosdep` or the relevant ROS 2 package manager for your distribution.

---

## Notes

- Update all absolute paths in the example commands according to your local dataset location.
- Use `opencv-python`, not `opencv-python-headless`, when OpenCV visualization windows are required.
- Open3D visualization requires valid OpenGL/GLX support. On headless machines, use off-screen rendering, X11 forwarding, or save-only visualization workflows.
- Large datasets and trained weights are intentionally hosted outside the GitHub repository.

---

## Citation

If you use HIMAR in your research, please cite the associated paper. The BibTeX entry will be updated after publication.

```bibtex
@ARTICLE{11732147,
  author={Imad, Muhammad and Shin, Soo Young},
  journal={IEEE Transactions on Instrumentation and Measurement}, 
  title={HIMAR: Human-Informed Map Augmentation With Panoramic LiDAR Imaging for Enhanced Robotic Search-and-Rescue}, 
  year={2026},
  volume={75},
  number={},
  pages={9705322-9705322},
  keywords={Laser radar;Estimation;Signal detection;Measurement;Distance measurement;Location awareness;Training;Filtering;Filters;Image sensors;3-D human landmark estimation;human-informed map augmentation;LiDAR-based measurement;panoramic LiDAR imagery;search-and-rescue (SAR) robotics},
  doi={10.1109/TIM.2026.3742101}}


```

---

## License

The license information will be updated. Until then, please contact the authors before redistributing the dataset, trained weights, or modified versions of the code.

---

## Contact

For questions, issues, or collaboration requests, please open a GitHub issue or contact the repository maintainer.
