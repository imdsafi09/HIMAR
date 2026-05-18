# HIMAR

**HIMAR: Human-Informed Map Augmentation with Panoramic LIDAR Imaging for Enhanced Robotic Search-and-Rescue**

---

## Overview

HIMAR is a novel framework designed to enhance robotic search and rescue (SAR) operations in disaster-affected or challenging environments. The framework integrates human-informed data with panoramic LiDAR imagery to create augmented maps, providing critical insights into environmental conditions and enabling precise localization of individuals. HIMAR leverages advanced detection, tracking, and mapping techniques to improve situational awareness and facilitate efficient SAR missions.

---


## 3D Data visualization
```bash
python3 viz_kitti_3d_labels.py   --velodyne-dir /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/3D_preparation/dataset/training/velodyne   --label-dir /dataset/training/label_2   --range-m 50   --per-box-color   --bg 1 1 1
```
## Sensor Modality Comparsion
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

## RoI generations for model training
```bash
python3 build_RoI_2d3d.py \
  --root ouster_dataset_pairs \
  --out /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/3D_preparation/ouster_dataset_pairs/ROI_pairs \
  --weights /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/3D_preparation/ouster_dataset_pairs/runs/detect/train3/weights/best.pt \
    --class-id 0 \
  --conf 0.25 \
  --imgsz-h 128 \
  --imgsz-w 1024 \
  --use-z-gate \
  --z-min -1.2 \
  --z-max 2.5 \
  --save-vis
```

## 3D Measurement and Absolute Human Bounding-Box estimation
```bash


python3 train_new_aabox.py \
  --data-root /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/3D_preparation/ouster_dataset_pairs/ROI_pairs \
  --manifest /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/3D_preparation/ouster_dataset_pairs/ROI_pairs/manifest.jsonl \
  --out-ckpt /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/3D_preparation/ouster_dataset_pairs/checkpoints/aabox_residual.pt \
  --epochs 60 \
  --batch 16 \
  --lr 2e-4  
