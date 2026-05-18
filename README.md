# HIMAR

**HIMAR: Human-Informed Map Augmentation with Panoramic LIDAR Imaging for Enhanced Robotic Search-and-Rescue**

---

## Overview

HIMAR is a novel framework designed to enhance robotic search and rescue (SAR) operations in disaster-affected or challenging environments. The framework integrates human-informed data with panoramic LiDAR imagery to create augmented maps, providing critical insights into environmental conditions and enabling precise localization of individuals. HIMAR leverages advanced detection, tracking, and mapping techniques to improve situational awareness and facilitate efficient SAR missions.

---


## 3D Data visualization
```bash
python3 viz_kitti_3d_labels.py   --velodyne-dir /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/3D_preparation/dataset/training/velodyne   --label-dir /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/3D_preparation/dataset/training/label_2   --range-m 50   --per-box-color   --bg 1 1 1
```
## Sensor Modality Comparsion
```bash

python3 sensor_modality_comparison.py \
  --videos-dir /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/dataset/final_2D/rosbag2video/videos  \
  --weights-dir /media/imad/908a11c3-5e3f-47d4-9d8e-cfafbebcfe31/home/imad/Response_to_reviewe_HIMAR/dataset/final_2D/rosbag2video/weights \
  --device cuda:0 \
  --imgsz 1024 \
  --conf 0.20 \
  --panel-w 1700 \
  --panel-h 300 \
  --save-video \
  --output sensor_modality_comparison.mp4
