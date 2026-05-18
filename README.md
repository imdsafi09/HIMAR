# HIMAR

**HIMAR: Human-Informed Map Augmentation with Panoramic LIDAR Imaging for Enhanced Robotic Search-and-Rescue**

---

## Overview

HIMAR is a novel framework designed to enhance robotic search and rescue (SAR) operations in disaster-affected or challenging environments. The framework integrates human-informed data with panoramic LiDAR imagery to create augmented maps, providing critical insights into environmental conditions and enabling precise localization of individuals. HIMAR leverages advanced detection, tracking, and mapping techniques to improve situational awareness and facilitate efficient SAR missions.

---

## Dataset and Trained Weights

The dataset and trained weight files are available at:

[Google Drive: HIMAR Dataset and Trained Weights](https://drive.google.com/drive/folders/1TjSBoYKJlfKW6LYp5LUuW4glemcBcMxY?usp=sharing)

---

## 3D Data Visualization
```bash
python3 viz_kitti_3d_labels.py   --velodyne-dir /dataset/training/velodyne   --label-dir /dataset/training/label_2   --range-m 50   --per-box-color   --bg 1 1 1
```

## Sensor Modality Comparison
```bash
python3 sensor_modality_comparison.py \
  --videos-dir videos  \
  --weights-dir weights \
  --device cuda:0 \
  --imgsz 1024 \
  --conf 0.20 \
  --panel-w 1700 \
  --panel-h 300 \
  --save-video \
  --output sensor_modality_comparison.mp4
```

## Dataset Statistics
```bash
python3 dataset_statistics.py   --root /dataset  --outdir dataset_statistics \
  --split training \
  --subset-mode full
```

## 2D Real-Time Inference Performance with SAHI On/Off
```bash
python3 inference_vid.py \
  --video video.mp4 \
  --weights /weights/best.pt \
  --device cuda:0 \
  --sahi off \
  --force-grayscale
```

## RoI Generation for Model Training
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

## RoI Pair Visualization
```bash
python3 visualize_roi_pairs.py --root /ROI_pairs \
  --q-low 3 --q-high 97 \
  --z-filter-percentile 8
```

## 3D Measurement and Absolute Human Bounding-Box Estimation
```bash
python3 train_new_aabox.py \
  --data-root /ROI_pairs \
  --manifest /ROI_pairs/manifest.jsonl \
  --out-ckpt /checkpoints/aabox_residual.pt \
  --epochs 60 \
  --batch 16 \
  --lr 2e-4
```

## Run with ROS 2
```bash
cd 3D_detector
colcon build
source install/setup.bash
ros2 run lidar_processing_pkg lidar_processing_node
```
