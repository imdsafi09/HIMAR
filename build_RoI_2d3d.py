#!/usr/bin/env python3
import os
import json
import argparse
from pathlib import Path

import numpy as np
import cv2
from ultralytics import YOLO
from sklearn.cluster import DBSCAN


def clip_bbox(x1, y1, x2, y2, W, H):
    x1 = int(np.clip(x1, 0, W - 1))
    x2 = int(np.clip(x2, 0, W - 1))
    y1 = int(np.clip(y1, 0, H - 1))
    y2 = int(np.clip(y2, 0, H - 1))
    return x1, y1, x2, y2


def expand_bbox(x1, y1, x2, y2, W, H, expand_ratio=0.25):
    w = x2 - x1
    h = y2 - y1
    dx = int(round(w * expand_ratio))
    dy = int(round(h * expand_ratio))
    xx1 = int(np.clip(x1 - dx, 0, W - 1))
    yy1 = int(np.clip(y1 - dy, 0, H - 1))
    xx2 = int(np.clip(x2 + dx, 0, W - 1))
    yy2 = int(np.clip(y2 + dy, 0, H - 1))
    if xx2 <= xx1:
        xx2 = min(W - 1, xx1 + 1)
    if yy2 <= yy1:
        yy2 = min(H - 1, yy1 + 1)
    return xx1, yy1, xx2, yy2


def get_class_name(names, cls_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(cls_id, cls_id))
    if isinstance(names, (list, tuple)) and 0 <= cls_id < len(names):
        return str(names[cls_id])
    return str(cls_id)


def signal16_to_bgr8(
    sig16: np.ndarray,
    p_low: float = 1.0,
    p_high: float = 99.5,
    use_log: bool = True,
    clahe_clip: float = 2.0,
    clahe_grid: int = 8,
) -> np.ndarray:
    """
    Robust mono16 -> mono8 -> BGR conversion for LiDAR signal images.
    Better than global max-normalization because it suppresses outliers.
    """
    if sig16 is None or sig16.size == 0:
        raise ValueError("Empty signal image")

    x = sig16.astype(np.float32)
    finite = np.isfinite(x)
    if not np.any(finite):
        raise ValueError("Signal image contains no finite values")

    vals = x[finite]
    lo, hi = np.percentile(vals, [p_low, p_high])
    if hi <= lo + 1e-6:
        img8 = np.zeros_like(sig16, dtype=np.uint8)
        return cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)

    x = np.clip(x, lo, hi)
    x = x - lo

    if use_log:
        x = np.log1p(x)

    x = x - np.nanmin(x)
    mx = float(np.nanmax(x))
    if mx > 1e-6:
        x = x / mx
    else:
        x = np.zeros_like(x, dtype=np.float32)

    img8 = np.clip(x * 255.0, 0, 255).astype(np.uint8)

    if clahe_clip > 0.0 and clahe_grid > 1:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(clahe_grid, clahe_grid))
        img8 = clahe.apply(img8)

    return cv2.cvtColor(img8, cv2.COLOR_GRAY2BGR)


def roi_xyzuv_from_organized(xyz_hw3: np.ndarray, x1, y1, x2, y2, stride: int):
    """
    Extract ROI XYZ points and their pixel coordinates (u,v) from organized cloud.
    Returns:
      pts: (N,3)
      uv : (N,2)  -> [u, v]
    """
    ys = np.arange(y1, y2, stride, dtype=np.int32)
    xs = np.arange(x1, x2, stride, dtype=np.int32)
    if ys.size == 0 or xs.size == 0:
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    roi_xyz = xyz_hw3[y1:y2:stride, x1:x2:stride, :].reshape(-1, 3)
    roi_uv = np.stack([grid_x.reshape(-1), grid_y.reshape(-1)], axis=1).astype(np.float32)

    mask = np.isfinite(roi_xyz).all(axis=1)
    pts = roi_xyz[mask].astype(np.float32)
    uv = roi_uv[mask].astype(np.float32)
    return pts, uv


def foreground_filter_xyzuv(
    pts: np.ndarray,
    uv: np.ndarray,
    use_z_gate: bool,
    z_min: float,
    z_max: float,
    radial_percentile_high: float,
    radial_margin: float,
):
    """
    Conservative foreground filtering:
      1) optional Z gate
      2) remove only extreme far-tail range outliers
    This is intentionally less aggressive than the original percentile-nearest filter.
    """
    if pts is None or pts.shape[0] == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
        )

    keep = np.ones(pts.shape[0], dtype=bool)

    if use_z_gate:
        z = pts[:, 2]
        keep &= (z >= z_min) & (z <= z_max)

    pts = pts[keep]
    uv = uv[keep]
    if pts.shape[0] == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
        )

    r = np.linalg.norm(pts[:, :3], axis=1)
    hi = float(np.percentile(r, radial_percentile_high))
    keep = r <= (hi + radial_margin)

    pts = pts[keep]
    uv = uv[keep]
    if pts.shape[0] == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 2), dtype=np.float32),
        )

    return pts.astype(np.float32), uv.astype(np.float32)


def robust_center_and_size(
    pts: np.ndarray,
    q_low: float,
    q_high: float,
    min_box: np.ndarray,
    max_box: np.ndarray,
):
    center = np.median(pts, axis=0).astype(np.float32)
    lo = np.percentile(pts, q_low, axis=0)
    hi = np.percentile(pts, q_high, axis=0)
    size = (hi - lo).astype(np.float32)
    size = np.maximum(size, 1e-3)
    size = np.clip(size, min_box, max_box).astype(np.float32)
    return center, size


def gaussian_prior(x, mu, sigma):
    sigma = max(float(sigma), 1e-6)
    return float(np.exp(-0.5 * ((float(x) - float(mu)) / sigma) ** 2))


def select_person_cluster(
    pts: np.ndarray,
    uv: np.ndarray,
    bbox_center_uv: np.ndarray,
    bbox_diag: float,
    q_low: float,
    q_high: float,
    min_box: np.ndarray,
    max_box: np.ndarray,
    eps_base: float,
    eps_scale: float,
    eps_min: float,
    eps_max: float,
    min_samples: int,
    min_cluster_points: int,
):
    """
    Human-aware clustering:
      - cluster in XY only
      - validate with 3D size priors
      - score clusters using compactness + alignment with ROI center + shape prior
    """
    if pts is None or pts.shape[0] < max(min_samples, min_cluster_points):
        return None

    xy = pts[:, :2]
    median_r = float(np.median(np.linalg.norm(xy, axis=1)))
    eps_xy = float(np.clip(eps_base + eps_scale * median_r, eps_min, eps_max))

    try:
        labels = DBSCAN(eps=eps_xy, min_samples=min_samples).fit_predict(xy)
    except Exception:
        return None

    valid = labels >= 0
    if not np.any(valid):
        return None

    uniq = np.unique(labels[valid])

    best = None
    best_score = -1e9

    for lab in uniq:
        idx = labels == lab
        c_pts = pts[idx]
        c_uv = uv[idx]

        n = c_pts.shape[0]
        if n < min_cluster_points:
            continue

        raw_center = np.median(c_pts, axis=0).astype(np.float32)
        lo = np.percentile(c_pts, q_low, axis=0)
        hi = np.percentile(c_pts, q_high, axis=0)
        raw_size = (hi - lo).astype(np.float32)

        width = float(raw_size[0])
        depth = float(raw_size[1])
        height = float(raw_size[2])

        if width < min_box[0] or width > max_box[0]:
            continue
        if depth < min_box[1] or depth > max_box[1]:
            continue
        if height < min_box[2] or height > max_box[2]:
            continue

        center, size = robust_center_and_size(
            c_pts,
            q_low=q_low,
            q_high=q_high,
            min_box=min_box,
            max_box=max_box,
        )

        # Compactness in XY
        c_xy_center = np.median(c_pts[:, :2], axis=0)
        spread_xy = float(np.median(np.linalg.norm(c_pts[:, :2] - c_xy_center, axis=1)))

        # Image-space alignment with bbox center
        uv_center = np.mean(c_uv, axis=0)
        uv_dist = float(np.linalg.norm(uv_center - bbox_center_uv))
        uv_score = np.exp(-uv_dist / max(0.35 * bbox_diag, 1.0))

        # Shape priors for upright person-like clusters
        n_score = min(np.log1p(n) / np.log1p(200.0), 1.0)
        compact_score = np.exp(-spread_xy / 0.35)
        height_score = gaussian_prior(height, 1.65, 0.55)
        width_score = gaussian_prior(width, 0.55, 0.30)
        depth_score = gaussian_prior(depth, 0.55, 0.30)

        verticality = min(1.5, height / max(max(width, depth), 1e-3))
        verticality_score = min(verticality / 2.0, 1.0)

        score = (
            1.50 * n_score
            + 2.20 * uv_score
            + 1.60 * compact_score
            + 1.80 * height_score
            + 1.10 * width_score
            + 1.10 * depth_score
            + 0.90 * verticality_score
        )

        if score > best_score:
            best_score = score
            best = {
                "pts": c_pts.astype(np.float32),
                "uv": c_uv.astype(np.float32),
                "center": center.astype(np.float32),
                "size": size.astype(np.float32),
                "raw_size": raw_size.astype(np.float32),
                "uv_center": uv_center.astype(np.float32),
                "uv_dist": uv_dist,
                "spread_xy": spread_xy,
                "score": float(score),
                "n_points": int(n),
                "eps_xy": float(eps_xy),
                "median_range_xy": float(median_r),
            }

    return best


def _find_subdir(root: Path, candidates):
    for name in candidates:
        p = root / name
        if p.is_dir():
            return p
    return None


def _find_subdir_recursive(root: Path, candidates, max_depth=2):
    root = root.resolve()
    dirs = [root]
    for d in root.rglob("*"):
        if not d.is_dir():
            continue
        try:
            rel = d.relative_to(root)
            depth = len(rel.parts)
        except Exception:
            depth = 999
        if depth <= max_depth:
            dirs.append(d)

    for base in dirs:
        for name in candidates:
            p = base / name
            if p.is_dir():
                return p
    return None


def main():
    ap = argparse.ArgumentParser()

    # Input paired dataset
    ap.add_argument("--root", required=True, help="Root folder containing signal/ cloud/ meta/")
    ap.add_argument("--out", required=True, help="Output samples folder")

    # Optional explicit subdirs
    ap.add_argument("--signal-dir", default="", help="Optional: explicit signal directory")
    ap.add_argument("--cloud-dir", default="", help="Optional: explicit cloud directory")
    ap.add_argument("--meta-dir", default="", help="Optional: explicit meta directory")

    # YOLO inference
    ap.add_argument("--weights", required=True, help="YOLO weights path")
    ap.add_argument("--class-id", type=int, default=0, help="Class id to keep (0=person for COCO)")
    ap.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold")
    ap.add_argument("--imgsz-h", type=int, default=128, help="YOLO inference height")
    ap.add_argument("--imgsz-w", type=int, default=1024, help="YOLO inference width")
    ap.add_argument("--max-frames", type=int, default=0, help="Process at most N frames (0=all)")

    # Signal preprocessing
    ap.add_argument("--sig-p-low", type=float, default=1.0, help="Low percentile for signal clipping")
    ap.add_argument("--sig-p-high", type=float, default=99.5, help="High percentile for signal clipping")
    ap.add_argument("--sig-no-log", action="store_true", help="Disable log compression in signal preprocessing")
    ap.add_argument("--clahe-clip", type=float, default=2.0, help="CLAHE clip limit (0 disables)")
    ap.add_argument("--clahe-grid", type=int, default=8, help="CLAHE tile grid size")

    # ROI extraction + filtering
    ap.add_argument("--roi-stride", type=int, default=2, help="Subsample step in ROI extraction")
    ap.add_argument("--min-points", type=int, default=30, help="Minimum points after filtering")
    ap.add_argument("--use-z-gate", action="store_true", help="Enable Z gating")
    ap.add_argument("--z-min", type=float, default=-1.2)
    ap.add_argument("--z-max", type=float, default=2.5)
    ap.add_argument("--radial-percentile-high", type=float, default=98.0, help="High percentile for far-tail clipping")
    ap.add_argument("--radial-margin", type=float, default=0.40, help="Extra radial margin after percentile clipping")

    # Box statistics / shape priors
    ap.add_argument("--q-low", type=float, default=5.0)
    ap.add_argument("--q-high", type=float, default=95.0)
    ap.add_argument("--min-box-x", type=float, default=0.18)
    ap.add_argument("--min-box-y", type=float, default=0.18)
    ap.add_argument("--min-box-z", type=float, default=0.80)
    ap.add_argument("--max-box-x", type=float, default=1.00)
    ap.add_argument("--max-box-y", type=float, default=1.00)
    ap.add_argument("--max-box-z", type=float, default=2.30)

    # Save compact clusters
    ap.add_argument("--max-roi-points", type=int, default=2048, help="Downsample selected cluster points to this max")
    ap.add_argument("--seed", type=int, default=42, help="Random seed for point downsampling")
    ap.add_argument("--save-vis", action="store_true", help="Save bbox visualization")

    # Human-aware clustering
    ap.add_argument("--gt-expand-ratio", type=float, default=0.35, help="Expand bbox for GT clustering ROI")
    ap.add_argument("--dbscan-eps-base", type=float, default=0.18, help="Base DBSCAN eps in meters")
    ap.add_argument("--dbscan-eps-scale", type=float, default=0.020, help="Extra eps per meter of median range")
    ap.add_argument("--dbscan-eps-min", type=float, default=0.18, help="Minimum DBSCAN eps")
    ap.add_argument("--dbscan-eps-max", type=float, default=0.55, help="Maximum DBSCAN eps")
    ap.add_argument("--dbscan-min-samples", type=int, default=10, help="DBSCAN min_samples")
    ap.add_argument("--min-cluster-points", type=int, default=12, help="Minimum points in accepted cluster")

    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    root = Path(args.root)

    # Resolve dirs
    if args.signal_dir.strip():
        sig_dir = Path(args.signal_dir).expanduser()
        if not sig_dir.is_absolute():
            sig_dir = (root / sig_dir).resolve()
    else:
        sig_dir = _find_subdir(root, ["signal", "signals", "signal_images", "signal_image"])
        if sig_dir is None:
            sig_dir = _find_subdir_recursive(root, ["signal", "signals", "signal_images", "signal_image"], max_depth=2)

    if args.cloud_dir.strip():
        pc_dir = Path(args.cloud_dir).expanduser()
        if not pc_dir.is_absolute():
            pc_dir = (root / pc_dir).resolve()
    else:
        pc_dir = _find_subdir(root, ["cloud", "clouds", "pointcloud", "point_cloud", "points"])
        if pc_dir is None:
            pc_dir = _find_subdir_recursive(root, ["cloud", "clouds", "pointcloud", "point_cloud", "points"], max_depth=2)

    if args.meta_dir.strip():
        meta_dir = Path(args.meta_dir).expanduser()
        if not meta_dir.is_absolute():
            meta_dir = (root / meta_dir).resolve()
    else:
        meta_dir = _find_subdir(root, ["meta", "metadata", "metas"])
        if meta_dir is None:
            meta_dir = _find_subdir_recursive(root, ["meta", "metadata", "metas"], max_depth=2)

    if sig_dir is None or pc_dir is None or (not sig_dir.is_dir()) or (not pc_dir.is_dir()):
        raise RuntimeError(
            "Invalid root structure.\n"
            f"Given root: {root.resolve()}\n"
            f"Could not find required folders.\n"
            f"Expected something like:\n"
            f"  <root>/signal/ (or signals/ or signal_images/)\n"
            f"  <root>/cloud/  (or points/ or point_cloud/)\n"
            f"Tip: run `find {root} -maxdepth 3 -type d` and check folder names."
        )

    if meta_dir is None or (not meta_dir.is_dir()):
        meta_dir = None

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    out_imgs = out / "roi_images"
    out_pts = out / "roi_points"
    out_vis = out / "vis"
    out_imgs.mkdir(exist_ok=True)
    out_pts.mkdir(exist_ok=True)
    if args.save_vis:
        out_vis.mkdir(exist_ok=True)

    manifest_path = out / "manifest.jsonl"

    model = YOLO(args.weights)
    names = model.names

    min_box = np.array([args.min_box_x, args.min_box_y, args.min_box_z], dtype=np.float32)
    max_box = np.array([args.max_box_x, args.max_box_y, args.max_box_z], dtype=np.float32)

    sig_files = sorted(sig_dir.glob("signal_*.png"))
    if len(sig_files) == 0:
        sig_files = sorted(sig_dir.glob("*.png"))

    if args.max_frames > 0:
        sig_files = sig_files[:args.max_frames]

    print(f"[INFO] root: {root.resolve()}")
    print(f"[INFO] signal_dir: {sig_dir.resolve()}")
    print(f"[INFO] cloud_dir: {pc_dir.resolve()}")
    print(f"[INFO] meta_dir: {meta_dir.resolve() if meta_dir else 'None'}")
    print(f"[INFO] Frames: {len(sig_files)}")
    print(f"[INFO] Model: {args.weights}")
    print(f"[INFO] Writing to: {out.resolve()}")
    print(f"[INFO] Manifest: {manifest_path.resolve()}")
    print(
        "[INFO] Human-aware clustering:"
        f" eps_base={args.dbscan_eps_base}"
        f" eps_scale={args.dbscan_eps_scale}"
        f" eps_min={args.dbscan_eps_min}"
        f" eps_max={args.dbscan_eps_max}"
        f" min_samples={args.dbscan_min_samples}"
        f" min_cluster_points={args.min_cluster_points}"
    )

    written = 0
    skipped_frames = 0
    rejected_no_cloud = 0
    rejected_bad_shape = 0
    rejected_low_points = 0

    with open(manifest_path, "w") as mf:
        for fi, sig_path in enumerate(sig_files):
            if sig_path.stem.startswith("signal_"):
                fid = sig_path.stem.replace("signal_", "")
            else:
                fid = sig_path.stem

            pc_path = pc_dir / f"cloud_{fid}.npz"
            if not pc_path.exists():
                alt = pc_dir / f"{fid}.npz"
                if alt.exists():
                    pc_path = alt
                else:
                    skipped_frames += 1
                    continue

            meta = {}
            if meta_dir is not None:
                meta_path = meta_dir / f"meta_{fid}.json"
                if not meta_path.exists():
                    meta_path = meta_dir / f"{fid}.json"
                if meta_path.exists():
                    try:
                        with open(meta_path, "r") as f:
                            meta = json.load(f)
                    except Exception:
                        meta = {}

            sig16 = cv2.imread(str(sig_path), cv2.IMREAD_UNCHANGED)
            if sig16 is None:
                skipped_frames += 1
                continue

            with np.load(pc_path, allow_pickle=False) as npz:
                if "xyz" not in npz.files:
                    skipped_frames += 1
                    continue
                xyz = npz["xyz"]

            H, W = sig16.shape[:2]
            if xyz.shape[0] != H or xyz.shape[1] != W:
                skipped_frames += 1
                continue

            try:
                img_bgr = signal16_to_bgr8(
                    sig16,
                    p_low=args.sig_p_low,
                    p_high=args.sig_p_high,
                    use_log=(not args.sig_no_log),
                    clahe_clip=args.clahe_clip,
                    clahe_grid=args.clahe_grid,
                )
            except Exception:
                skipped_frames += 1
                continue

            res = model.predict(
                source=img_bgr,
                conf=args.conf,
                imgsz=(args.imgsz_h, args.imgsz_w),
                classes=[args.class_id],
                verbose=False,
            )

            if not res or res[0].boxes is None or len(res[0].boxes) == 0:
                continue

            boxes = res[0].boxes
            for bi in range(len(boxes)):
                b = boxes[bi]
                cls = int(b.cls[0]) if b.cls is not None else -1
                conf = float(b.conf[0]) if b.conf is not None else 0.0
                if cls != args.class_id:
                    continue

                x1, y1, x2, y2 = b.xyxy[0].tolist()
                x1, y1, x2, y2 = clip_bbox(x1, y1, x2, y2, W, H)
                if x2 <= x1 or y2 <= y1:
                    continue

                bbox_center_uv = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
                bbox_diag = float(np.hypot(x2 - x1, y2 - y1) + 1e-6)

                # Original ROI
                roi_pts, roi_uv = roi_xyzuv_from_organized(xyz, x1, y1, x2, y2, args.roi_stride)
                roi_pts, roi_uv = foreground_filter_xyzuv(
                    roi_pts,
                    roi_uv,
                    use_z_gate=args.use_z_gate,
                    z_min=args.z_min,
                    z_max=args.z_max,
                    radial_percentile_high=args.radial_percentile_high,
                    radial_margin=args.radial_margin,
                )

                if roi_pts.shape[0] < args.min_points:
                    rejected_low_points += 1
                    continue

                det_cluster = select_person_cluster(
                    roi_pts,
                    roi_uv,
                    bbox_center_uv=bbox_center_uv,
                    bbox_diag=bbox_diag,
                    q_low=args.q_low,
                    q_high=args.q_high,
                    min_box=min_box,
                    max_box=max_box,
                    eps_base=args.dbscan_eps_base,
                    eps_scale=args.dbscan_eps_scale,
                    eps_min=args.dbscan_eps_min,
                    eps_max=args.dbscan_eps_max,
                    min_samples=args.dbscan_min_samples,
                    min_cluster_points=args.min_cluster_points,
                )

                if det_cluster is None:
                    rejected_bad_shape += 1
                    continue

                pts_det = det_cluster["pts"]
                center = det_cluster["center"]
                size = det_cluster["size"]

                # Expanded ROI for stronger GT center estimation
                gx1, gy1, gx2, gy2 = expand_bbox(x1, y1, x2, y2, W, H, expand_ratio=args.gt_expand_ratio)
                gt_pts, gt_uv = roi_xyzuv_from_organized(xyz, gx1, gy1, gx2, gy2, args.roi_stride)
                gt_pts, gt_uv = foreground_filter_xyzuv(
                    gt_pts,
                    gt_uv,
                    use_z_gate=args.use_z_gate,
                    z_min=args.z_min,
                    z_max=args.z_max,
                    radial_percentile_high=args.radial_percentile_high,
                    radial_margin=args.radial_margin,
                )

                gt_cluster = None
                if gt_pts.shape[0] >= args.min_points:
                    gt_cluster = select_person_cluster(
                        gt_pts,
                        gt_uv,
                        bbox_center_uv=bbox_center_uv,
                        bbox_diag=bbox_diag,
                        q_low=args.q_low,
                        q_high=args.q_high,
                        min_box=min_box,
                        max_box=max_box,
                        eps_base=args.dbscan_eps_base,
                        eps_scale=args.dbscan_eps_scale,
                        eps_min=args.dbscan_eps_min,
                        eps_max=args.dbscan_eps_max,
                        min_samples=args.dbscan_min_samples,
                        min_cluster_points=args.min_cluster_points,
                    )

                if gt_cluster is not None:
                    center_gt = gt_cluster["center"].astype(np.float32)
                    gt_source = "expanded_cluster"
                    gt_score = float(gt_cluster["score"])
                    gt_n_points = int(gt_cluster["n_points"])
                else:
                    center_gt = center.astype(np.float32)
                    gt_source = "det_cluster_fallback"
                    gt_score = float(det_cluster["score"])
                    gt_n_points = int(det_cluster["n_points"])

                # Save only selected person-cluster points, not the whole ROI
                if pts_det.shape[0] > args.max_roi_points:
                    idx = rng.choice(pts_det.shape[0], size=args.max_roi_points, replace=False)
                    pts_save = pts_det[idx]
                else:
                    pts_save = pts_det

                roi16 = sig16[y1:y2, x1:x2].copy()

                sample_id = f"{fid}_{bi:02d}"
                roi_img_path = out_imgs / f"roi_{sample_id}.png"
                roi_pts_path = out_pts / f"pts_{sample_id}.npz"

                cv2.imwrite(str(roi_img_path), roi16)
                np.savez_compressed(
                    roi_pts_path,
                    pts=pts_save.astype(np.float32),
                    center=center.astype(np.float32),
                    center_gt=center_gt.astype(np.float32),
                    size=size.astype(np.float32),
                    raw_size=det_cluster["raw_size"].astype(np.float32),
                    bbox=np.array([x1, y1, x2, y2], dtype=np.int32),
                    conf=np.array([conf], dtype=np.float32),
                    cls=np.array([cls], dtype=np.int32),
                    frame_id=np.array([fid]),
                )

                if args.save_vis:
                    vis = img_bgr.copy()
                    cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 140, 255), 1)
                    label = (
                        f"{get_class_name(names, cls)} {conf:.2f} "
                        f"S={det_cluster['score']:.2f} N={det_cluster['n_points']}"
                    )
                    cv2.putText(
                        vis,
                        label,
                        (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.38,
                        (0, 140, 255),
                        1,
                        lineType=cv2.LINE_AA,
                    )
                    cv2.imwrite(str(out_vis / f"vis_{sample_id}.png"), vis)

                row = {
                    "sample_id": sample_id,
                    "frame_id": fid,
                    "roi_image": str(roi_img_path.relative_to(out)),
                    "roi_points": str(roi_pts_path.relative_to(out)),
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "conf": float(conf),
                    "class_id": int(cls),
                    "center_3d": center.tolist(),
                    "center_gt": center_gt.tolist(),
                    "size_3d": size.tolist(),
                    "roi_points_raw": int(roi_pts.shape[0]),
                    "cluster_points": int(det_cluster["n_points"]),
                    "cluster_score": float(det_cluster["score"]),
                    "cluster_uv_dist": float(det_cluster["uv_dist"]),
                    "cluster_spread_xy": float(det_cluster["spread_xy"]),
                    "cluster_eps_xy": float(det_cluster["eps_xy"]),
                    "cluster_median_range_xy": float(det_cluster["median_range_xy"]),
                    "gt_source": gt_source,
                    "gt_cluster_score": float(gt_score),
                    "gt_cluster_points": int(gt_n_points),
                    "num_points_saved": int(pts_save.shape[0]),
                    "meta": {
                        "t_image_ns": meta.get("t_image_ns", None),
                        "t_cloud_ns": meta.get("t_cloud_ns", None),
                        "dt_ms": meta.get("dt_ms", None),
                        "cloud_frame": meta.get("cloud_frame", None),
                    },
                }
                mf.write(json.dumps(row) + "\n")
                written += 1

            if (fi + 1) % 100 == 0:
                print(
                    f"[INFO] processed_frames={fi+1} "
                    f"samples_written={written} "
                    f"skipped_frames={skipped_frames} "
                    f"rejected_low_points={rejected_low_points} "
                    f"rejected_bad_shape={rejected_bad_shape}"
                )

    print(f"[DONE] samples_written={written}")
    print(f"[DONE] skipped_frames={skipped_frames}")
    print(f"[DONE] rejected_low_points={rejected_low_points}")
    print(f"[DONE] rejected_bad_shape={rejected_bad_shape}")
    print(f"[DONE] output={out.resolve()}")
    print(f"[DONE] manifest={manifest_path.resolve()}")


if __name__ == "__main__":
    main()
