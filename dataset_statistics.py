#!/usr/bin/env python3
"""
Selected dataset-analysis plot generator for IEEE TIM style.

Updated version:
- formal range-style palette for range-bin boxplots
- richer and clearer distance progression in panels (g) and (h)
- keeps the rest of the figure structure unchanged
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LinearSegmentedColormap

try:
    from PIL import Image
except Exception:
    Image = None


# -----------------------------------------------------------------------------
# Styling
# -----------------------------------------------------------------------------
BASE_EDGE = "#2E3F50"
GRID_MAJOR = "#C9CED4"
GRID_MINOR = "#E2E6EA"
TEXT_COLOR = "#1D1D1D"

BAR_PALETTE = [
    "#3F6F9F", "#5685B2", "#6D9BC1", "#86B1CF",
    "#4E9A92", "#68ADA4", "#86C0B6", "#C98B49",
    "#9C78AF", "#C45B61"
]

DENSITY_CMAP_MAIN = LinearSegmentedColormap.from_list(
    "formal_teal_blue",
    ["#7FB0C9", "#5F95B6", "#427A9D", "#2E607F", "#1E4560"]
)

DENSITY_CMAP_ALT = LinearSegmentedColormap.from_list(
    "formal_blue",
    ["#8EB7D1", "#6B9BBC", "#4D7FA4", "#345F83", "#223F5A"]
)

SCATTER_EDGE = "none"

# Updated formal range-style palette for (g) and (h)
BOX_COLORS = {
    "0-5":  "#1F5A8A",   # deep blue
    "5-10": "#3E7BA8",   # medium blue
    "10-20": "#6A9FC2",  # muted light blue
    "20-30": "#B88A52",  # formal amber-brown
    ">=30": "#8F4E3B",   # deep terracotta
}

BOX_MEAN_COLORS = {
    "0-5":  "#0F3552",
    "5-10": "#1F5375",
    "10-20": "#4E7894",
    "20-30": "#8E6230",
    ">=30": "#6E3427",
}

POINT_SUPPORT_COLORS = {
    "0-10": "#A9CFB1",
    "10-25": "#84BC93",
    "25-50": "#5DA46B",
    "50-100": "#3E8150",
    "100-250": "#2E6870",
    ">=250": "#1F4A54",
}


def setup_ieee_tim_style() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "axes.labelsize": 10.2,
        "axes.titlesize": 10.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 7.8,
        "figure.titlesize": 11.0,
        "axes.linewidth": 0.95,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
        "figure.dpi": 300,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
        "text.color": TEXT_COLOR,
    })


def style_axes(ax) -> None:
    ax.set_facecolor("white")
    ax.set_axisbelow(True)
    ax.minorticks_on()
    ax.grid(True, which="major", linestyle="--", linewidth=0.62, alpha=0.58, color="#C9CED4", zorder=0)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.40, alpha=0.34, color="#E3E7EB", zorder=0)
    for s in ax.spines.values():
        s.set_linewidth(0.92)
        s.set_color("#4A4A4A")
    ax.tick_params(width=0.82, length=3.6)


def add_panel_label(ax, label: str) -> None:
    ax.text(
        0.015, 0.985, label,
        transform=ax.transAxes,
        ha="left", va="top",
        fontsize=10.3,
        bbox=dict(facecolor="white", edgecolor="none", pad=0.15),
        zorder=10,
    )


# -----------------------------------------------------------------------------
# Data containers and parsing
# -----------------------------------------------------------------------------
@dataclass
class Object3D:
    cls: str
    x: float
    y: float
    z: float
    l: float
    w: float
    h: float
    ry: float

    @property
    def center_range_3d(self) -> float:
        return float(math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2))


@dataclass
class Object2D:
    cls_id: int
    xc: float
    yc: float
    w: float
    h: float
    area: float
    bw_px: float
    bh_px: float


def parse_kitti_label_line(line: str) -> Optional[Object3D]:
    p = line.strip().split()
    if len(p) < 15:
        return None
    try:
        return Object3D(
            cls=p[0],
            x=float(p[11]),
            y=float(p[12]),
            z=float(p[13]),
            h=float(p[8]),
            w=float(p[9]),
            l=float(p[10]),
            ry=float(p[14]),
        )
    except Exception:
        return None


def read_label_3d(path: Path) -> List[Object3D]:
    out = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = parse_kitti_label_line(line)
            if obj is not None:
                out.append(obj)
    return out


def read_image_size(path: Optional[Path]) -> Optional[Tuple[int, int]]:
    if path is None or not path.exists() or Image is None:
        return None
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


def image_brightness_mean(path: Optional[Path], thumb_size: int = 128) -> Optional[float]:
    if path is None or not path.exists() or Image is None:
        return None
    try:
        with Image.open(path) as im:
            im = im.convert("L")
            im.thumbnail((thumb_size, thumb_size))
            arr = np.asarray(im, dtype=np.float32)
            return float(arr.mean()) if arr.size else None
    except Exception:
        return None


def read_label_2d_yolo(path: Path, image_size: Optional[Tuple[int, int]]) -> List[Object2D]:
    out = []
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                cls_id = int(float(parts[0]))
                xc, yc, w, h = map(float, parts[1:5])
                if image_size is not None:
                    iw, ih = image_size
                    bw_px = w * iw
                    bh_px = h * ih
                    area = bw_px * bh_px
                else:
                    bw_px = w
                    bh_px = h
                    area = w * h
                out.append(Object2D(cls_id, xc, yc, w, h, area, bw_px, bh_px))
            except Exception:
                continue
    return out


def gather_ids(velodyne_dir: Path, label3d_dir: Path, label2d_dir: Path, image_dir: Path) -> List[str]:
    ids = set()
    if velodyne_dir.exists():
        ids.update(p.stem for p in velodyne_dir.glob("*.bin"))
    if label3d_dir.exists():
        ids.update(p.stem for p in label3d_dir.glob("*.txt"))
    if label2d_dir.exists():
        ids.update(p.stem for p in label2d_dir.glob("*.txt"))
    if image_dir.exists():
        ids.update(p.stem for p in image_dir.iterdir() if p.is_file())
    return sorted(ids)


def select_ids(ids: List[str], subset_mode: str, max_samples: int, sample_seed: int) -> List[str]:
    if subset_mode == "full" or len(ids) <= max_samples:
        return ids
    rng = np.random.default_rng(sample_seed)
    idx = np.sort(rng.choice(len(ids), size=max_samples, replace=False))
    return [ids[i] for i in idx]


def find_image_path(image_dir: Path, idx: str) -> Optional[Path]:
    for ext in [".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"]:
        p = image_dir / f"{idx}{ext}"
        if p.exists():
            return p
    return None


def rotation_y(ry: float) -> np.ndarray:
    c, s = math.cos(ry), math.sin(ry)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def count_points_in_oriented_box_chunked(points_xyz: np.ndarray, obj: Object3D, chunk_size: int = 200000) -> int:
    if points_xyz.size == 0:
        return 0
    center = np.array([obj.x, obj.y, obj.z], dtype=np.float32)
    R = rotation_y(obj.ry)
    total = 0
    n = points_xyz.shape[0]
    for start in range(0, n, chunk_size):
        chunk = points_xyz[start:start + chunk_size]
        local = (chunk - center[None, :]) @ R
        mask = (
            (np.abs(local[:, 0]) <= obj.l / 2.0) &
            (np.abs(local[:, 1]) <= obj.h / 2.0) &
            (np.abs(local[:, 2]) <= obj.w / 2.0)
        )
        total += int(mask.sum())
    return total


def read_bin_cloud(path: Path, stride: int = 1) -> Optional[np.ndarray]:
    try:
        arr = np.fromfile(str(path), dtype=np.float32)
        if arr.size == 0:
            return np.zeros((0, 4), dtype=np.float32)
        if arr.size % 4 != 0:
            return None
        arr = arr.reshape(-1, 4)
        if stride > 1:
            arr = arr[::stride]
        return arr
    except Exception:
        return None


def range_bin_label(r: float) -> str:
    if r < 5:
        return "0-5"
    if r < 10:
        return "5-10"
    if r < 20:
        return "10-20"
    if r < 30:
        return "20-30"
    return ">=30"


def points_bin_label(n: int) -> str:
    if n < 10:
        return "0-10"
    if n < 25:
        return "10-25"
    if n < 50:
        return "25-50"
    if n < 100:
        return "50-100"
    if n < 250:
        return "100-250"
    return ">=250"


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------
def save_hist(ax, values: np.ndarray, bins: int, xlabel: str, ylabel: str, panel_label: str, color: str) -> None:
    if values.size:
        ax.hist(values, bins=bins, color=color, edgecolor=BASE_EDGE, linewidth=0.55, alpha=0.92, zorder=3)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    add_panel_label(ax, panel_label)


def save_bar_counter_range_style(ax, counter: Counter, xlabel: str, ylabel: str, panel_label: str) -> None:
    if counter:
        labels = sorted(counter.keys(), key=lambda x: int(x))
        vals = [counter[k] for k in labels]
        x = np.arange(len(labels))
        colors = cm.get_cmap("cividis")(np.linspace(0.18, 0.88, len(labels)))
        ax.bar(x, vals, color=colors, edgecolor=BASE_EDGE, linewidth=0.62, width=0.74, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    add_panel_label(ax, panel_label)


def _density_colors(x: np.ndarray, y: np.ndarray, bins: int = 120, cmap=DENSITY_CMAP_MAIN):
    x = np.asarray(x)
    y = np.asarray(y)

    x_edges = np.linspace(np.min(x), np.max(x), bins + 1)
    y_edges = np.linspace(np.min(y), np.max(y), bins + 1)

    H, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])

    xi = np.clip(np.digitize(x, x_edges) - 1, 0, bins - 1)
    yi = np.clip(np.digitize(y, y_edges) - 1, 0, bins - 1)
    density = H[xi, yi]

    density = np.log1p(density)
    density = (density - density.min()) / (density.max() - density.min() + 1e-12)
    density = 0.25 + 0.75 * density
    colors = cmap(density)

    order = np.argsort(density)
    return x[order], y[order], colors[order]


def save_scatter_area_vs_y(ax, x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, panel_label: str) -> None:
    if x.size and y.size:
        xs, ys, colors = _density_colors(x, y, bins=130, cmap=DENSITY_CMAP_MAIN)
        ax.scatter(
            xs, ys,
            c=colors,
            s=9,
            alpha=0.88,
            edgecolors=SCATTER_EDGE,
            linewidths=0.0,
            zorder=3,
            rasterized=True,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    add_panel_label(ax, panel_label)


def save_scatter_center_distribution(ax, x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, panel_label: str) -> None:
    if x.size and y.size:
        xs, ys, colors = _density_colors(x, y, bins=135, cmap=DENSITY_CMAP_ALT)
        ax.scatter(
            xs, ys,
            c=colors,
            s=8,
            alpha=0.86,
            edgecolors=SCATTER_EDGE,
            linewidths=0.0,
            zorder=3,
            rasterized=True,
        )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    add_panel_label(ax, panel_label)


def save_scatter_width_vs_height(ax, x: np.ndarray, y: np.ndarray, xlabel: str, ylabel: str, panel_label: str) -> None:
    if x.size and y.size:
        xs, ys, colors = _density_colors(x, y, bins=125, cmap=DENSITY_CMAP_MAIN)
        ax.scatter(
            xs, ys,
            c=colors,
            s=8,
            alpha=0.84,
            edgecolors=SCATTER_EDGE,
            linewidths=0.0,
            zorder=3,
            rasterized=True,
        )

        if len(x) > 20:
            order = np.argsort(x)
            x_sorted = x[order]
            y_sorted = y[order]
            bins = np.linspace(x_sorted.min(), x_sorted.max(), 34)
            x_centers = 0.5 * (bins[:-1] + bins[1:])
            mean_x, mean_y = [], []
            for i in range(len(bins) - 1):
                m = (x_sorted >= bins[i]) & (x_sorted < bins[i + 1])
                if np.any(m):
                    mean_x.append(x_centers[i])
                    mean_y.append(np.mean(y_sorted[m]))
            if len(mean_x) > 3:
                ax.plot(mean_x, mean_y, color="#1F4C6B", linewidth=1.15, alpha=0.95, zorder=4)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    add_panel_label(ax, panel_label)


def save_range_boxplot(ax, groups: Dict[str, List[float]], ylabel: str, panel_label: str) -> None:
    labels = [k for k in ["0-5", "5-10", "10-20", "20-30", ">=30"] if k in groups and len(groups[k]) > 0]
    data = [groups[k] for k in labels]

    if data:
        bp = ax.boxplot(
            data,
            patch_artist=True,
            widths=0.58,
            showfliers=False,
            medianprops=dict(color="#1A1A1A", linewidth=1.05),
            whiskerprops=dict(color=BASE_EDGE, linewidth=0.82),
            capprops=dict(color=BASE_EDGE, linewidth=0.82),
            boxprops=dict(linewidth=0.88, color=BASE_EDGE),
        )

        for i, patch in enumerate(bp["boxes"]):
            label = labels[i]
            patch.set_facecolor(BOX_COLORS.get(label, "#3E7BA8"))
            patch.set_edgecolor(BASE_EDGE)
            patch.set_alpha(0.96)

        for median in bp["medians"]:
            median.set_color("#1F1F1F")
            median.set_linewidth(1.05)

        means = [np.mean(v) for v in data]
        mean_colors = [BOX_MEAN_COLORS.get(label, "#1F1F1F") for label in labels]
        ax.scatter(
            np.arange(1, len(labels) + 1),
            means,
            marker="D",
            s=24,
            c=mean_colors,
            alpha=0.95,
            zorder=4,
            linewidths=0.45,
            edgecolors="white",
        )

        ax.set_xticks(range(1, len(labels) + 1))
        ax.set_xticklabels(labels)

    ax.set_xlabel("Range bin (m)")
    ax.set_ylabel(ylabel)
    add_panel_label(ax, panel_label)


def save_point_support_grouped_bar(ax, support_counts: Dict[str, int], panel_label: str) -> None:
    labels = [k for k in ["0-10", "10-25", "25-50", "50-100", "100-250", ">=250"] if k in support_counts]
    vals = [support_counts[k] for k in labels]
    colors = [POINT_SUPPORT_COLORS.get(k, BAR_PALETTE[4]) for k in labels]
    if vals:
        x = np.arange(len(labels))
        ax.bar(x, vals, color=colors, edgecolor=BASE_EDGE, linewidth=0.60, width=0.70, zorder=3)
        ax.set_xticks([np.mean(x)])
        ax.set_xticklabels(["Pedestrian"])
    ax.set_ylabel("3D point-support count")
    add_panel_label(ax, panel_label)


def write_summary_csv(out_csv: Path, overview_rows: List[Tuple[str, str]]) -> None:
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k, v in overview_rows:
            w.writerow([k, v])


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Selected IEEE TIM-style dataset plots.")
    parser.add_argument("--root", type=str, required=True)
    parser.add_argument("--outdir", type=str, required=True)
    parser.add_argument("--split", type=str, default="training")
    parser.add_argument("--subset-mode", type=str, choices=["sample", "full"], default="full")
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--brightness-thumb", type=int, default=128)
    parser.add_argument("--max-scatter-points", type=int, default=15000)
    parser.add_argument("--cloud-stride", type=int, default=1)
    parser.add_argument("--box-chunk-size", type=int, default=200000)
    parser.add_argument("--progress-every", type=int, default=200)
    args = parser.parse_args()

    setup_ieee_tim_style()

    root = Path(args.root)
    split_dir = root if (root / "velodyne").exists() else root / args.split
    velodyne_dir = split_dir / "velodyne"
    label3d_dir = split_dir / "label_2"
    label2d_dir = split_dir / "label_2d"
    image_dir = split_dir / "image_2"

    outdir = Path(args.outdir)
    figdir = outdir / "figures_selected"
    tabledir = outdir / "tables_selected"
    figdir.mkdir(parents=True, exist_ok=True)
    tabledir.mkdir(parents=True, exist_ok=True)

    all_ids = gather_ids(velodyne_dir, label3d_dir, label2d_dir, image_dir)
    ids = select_ids(all_ids, args.subset_mode, args.max_samples, args.sample_seed)

    objects_per_frame = Counter()
    image_brightness = []
    object_center_ranges = []
    lidar_point_ranges = []
    bbox_center_x = []
    bbox_center_y = []
    bbox_width_px = []
    bbox_height_px = []
    bbox_area = []
    bbox_center_y_for_area = []
    range_groups_points = defaultdict(list)
    range_groups_bboxarea = defaultdict(list)
    point_support_counter = Counter()

    rng = np.random.default_rng(42)

    for i, idx in enumerate(ids, start=1):
        cloud_path = velodyne_dir / f"{idx}.bin"
        label3d_path = label3d_dir / f"{idx}.txt"
        label2d_path = label2d_dir / f"{idx}.txt"
        image_path = find_image_path(image_dir, idx)

        cloud = None
        if cloud_path.exists():
            cloud = read_bin_cloud(cloud_path, stride=max(1, args.cloud_stride))
            if cloud is not None and cloud.shape[0] > 0:
                pr = np.linalg.norm(cloud[:, :3], axis=1)
                lidar_point_ranges.extend(pr.tolist())

        objs3d = read_label_3d(label3d_path) if label3d_path.exists() else []
        objects_per_frame[len(objs3d)] += 1
        for o in objs3d:
            rr = o.center_range_3d
            object_center_ranges.append(rr)
            if cloud is not None and cloud.shape[0] > 0:
                try:
                    npts = count_points_in_oriented_box_chunked(cloud[:, :3], o, args.box_chunk_size)
                    range_groups_points[range_bin_label(rr)].append(float(npts))
                    point_support_counter[points_bin_label(npts)] += 1
                except Exception:
                    pass

        img_size = read_image_size(image_path)
        b = image_brightness_mean(image_path, thumb_size=args.brightness_thumb)
        if b is not None:
            image_brightness.append(b)

        objs2d = read_label_2d_yolo(label2d_path, img_size) if label2d_path.exists() else []
        for o in objs2d:
            bbox_center_x.append(o.xc)
            bbox_center_y.append(o.yc)
            bbox_width_px.append(o.bw_px)
            bbox_height_px.append(o.bh_px)
            bbox_area.append(o.area)
            bbox_center_y_for_area.append(o.yc)

        if objs3d and objs2d:
            m = min(len(objs3d), len(objs2d))
            for j in range(m):
                rr = objs3d[j].center_range_3d
                range_groups_bboxarea[range_bin_label(rr)].append(float(objs2d[j].area))

        if args.progress_every > 0 and i % args.progress_every == 0:
            print(f"[{i}/{len(ids)}] processed")

    image_brightness = np.asarray(image_brightness, dtype=np.float64)
    object_center_ranges = np.asarray(object_center_ranges, dtype=np.float64)
    lidar_point_ranges = np.asarray(lidar_point_ranges, dtype=np.float64)
    bbox_center_x = np.asarray(bbox_center_x, dtype=np.float64)
    bbox_center_y = np.asarray(bbox_center_y, dtype=np.float64)
    bbox_width_px = np.asarray(bbox_width_px, dtype=np.float64)
    bbox_height_px = np.asarray(bbox_height_px, dtype=np.float64)
    bbox_area = np.asarray(bbox_area, dtype=np.float64)
    bbox_center_y_for_area = np.asarray(bbox_center_y_for_area, dtype=np.float64)

    def downsample_pair(x: np.ndarray, y: np.ndarray, max_n: int) -> Tuple[np.ndarray, np.ndarray]:
        n = min(len(x), len(y))
        if n <= max_n:
            return x[:n], y[:n]
        idx = rng.choice(n, size=max_n, replace=False)
        return x[idx], y[idx]

    cx_ds, cy_ds = downsample_pair(bbox_center_x, bbox_center_y, args.max_scatter_points)
    bw_ds, bh_ds = downsample_pair(bbox_width_px, bbox_height_px, args.max_scatter_points)
    cyr_ds, area_ds = downsample_pair(bbox_center_y_for_area, bbox_area, args.max_scatter_points)

    fig, axs = plt.subplots(2, 5, figsize=(19.2, 7.4), facecolor="white")
    fig.subplots_adjust(left=0.045, right=0.992, bottom=0.075, top=0.975, wspace=0.27, hspace=0.33)
    axs = np.ravel(axs)
    for ax in axs:
        style_axes(ax)

    save_bar_counter_range_style(axs[0], objects_per_frame, "Objects per frame", "Count", "(a)")
    save_hist(axs[1], image_brightness, 28, "Mean image brightness", "Frequency", "(b)", BAR_PALETTE[4])
    save_hist(axs[2], object_center_ranges, 30, "Object center range (m)", "Frequency", "(c)", BAR_PALETTE[7])
    save_scatter_area_vs_y(axs[3], cyr_ds, area_ds, "2D bounding-box center Y", "2D bounding-box area", "(d)")
    save_scatter_center_distribution(axs[4], cx_ds, cy_ds, "2D bounding-box center X", "2D bounding-box center Y", "(e)")
    save_scatter_width_vs_height(axs[5], bw_ds, bh_ds, "2D bounding-box width", "2D bounding-box height", "(f)")
    save_range_boxplot(axs[6], range_groups_points, "LiDAR points per object", "(g)")
    save_range_boxplot(axs[7], range_groups_bboxarea, "2D bounding-box area (px$^2$)", "(h)")
    save_hist(axs[8], lidar_point_ranges, 36, "LiDAR point range (m)", "Point frequency", "(i)", BAR_PALETTE[9])
    save_point_support_grouped_bar(axs[9], point_support_counter, "(j)")

    fig.savefig(figdir / "fig_selected_dataset_statistics_panel_2x5.png", facecolor="white")
    plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.35), facecolor="white")
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.18, top=0.97, wspace=0.28)
    axs = np.ravel(axs)
    for ax in axs:
        style_axes(ax)
    save_range_boxplot(axs[0], range_groups_points, "LiDAR points per object", "(a)")
    save_range_boxplot(axs[1], range_groups_bboxarea, "2D bounding-box area (px$^2$)", "(b)")
    fig.savefig(figdir / "fig_range_effects_pair.png", facecolor="white")
    plt.close(fig)

    f, ax = plt.subplots(figsize=(4.35, 3.35), facecolor="white")
    style_axes(ax)
    save_hist(ax, lidar_point_ranges, 36, "LiDAR point range (m)", "Point frequency", "(a)", BAR_PALETTE[9])
    f.savefig(figdir / "hist_lidar_point_range.png", facecolor="white")
    plt.close(f)

    f, ax = plt.subplots(figsize=(4.35, 3.35), facecolor="white")
    style_axes(ax)
    save_point_support_grouped_bar(ax, point_support_counter, "(b)")
    f.savefig(figdir / "bar_3d_point_support_count.png", facecolor="white")
    plt.close(f)

    individual_specs = [
        ("bar_objects_per_frame.png", lambda ax: save_bar_counter_range_style(ax, objects_per_frame, "Objects per frame", "Count", "(a)")),
        ("hist_image_brightness.png", lambda ax: save_hist(ax, image_brightness, 28, "Mean image brightness", "Frequency", "(a)", BAR_PALETTE[4])),
        ("hist_object_center_range.png", lambda ax: save_hist(ax, object_center_ranges, 30, "Object center range (m)", "Frequency", "(a)", BAR_PALETTE[7])),
        ("scatter_2d_area_vs_vertical_position.png", lambda ax: save_scatter_area_vs_y(ax, cyr_ds, area_ds, "2D bounding-box center Y", "2D bounding-box area", "(a)")),
        ("scatter_2d_center_distribution.png", lambda ax: save_scatter_center_distribution(ax, cx_ds, cy_ds, "2D bounding-box center X", "2D bounding-box center Y", "(a)")),
        ("scatter_2d_width_vs_height.png", lambda ax: save_scatter_width_vs_height(ax, bw_ds, bh_ds, "2D bounding-box width", "2D bounding-box height", "(a)")),
        ("boxplot_points_per_object_by_range.png", lambda ax: save_range_boxplot(ax, range_groups_points, "LiDAR points per object", "(a)")),
        ("boxplot_bboxarea_by_range.png", lambda ax: save_range_boxplot(ax, range_groups_bboxarea, "2D bounding-box area (px$^2$)", "(a)")),
    ]

    for name, fn in individual_specs:
        f, ax = plt.subplots(figsize=(4.35, 3.35), facecolor="white")
        style_axes(ax)
        fn(ax)
        f.savefig(figdir / name, facecolor="white")
        plt.close(f)

    summary_rows = [
        ("frames_available", str(len(all_ids))),
        ("frames_processed", str(len(ids))),
        ("num_3d_objects", str(len(object_center_ranges))),
        ("num_2d_objects", str(len(bbox_area))),
        ("num_lidar_points_sampled", str(len(lidar_point_ranges))),
        ("mean_image_brightness", f"{float(np.mean(image_brightness)):.4f}" if len(image_brightness) else ""),
        ("mean_object_center_range_m", f"{float(np.mean(object_center_ranges)):.4f}" if len(object_center_ranges) else ""),
        ("mean_bbox_area", f"{float(np.mean(bbox_area)):.4f}" if len(bbox_area) else ""),
    ]
    write_summary_csv(tabledir / "selected_statistics_summary.csv", summary_rows)

    print("=" * 88)
    print("Selected TIM-style dataset plots completed")
    print("=" * 88)
    print(f"Input split directory : {split_dir}")
    print(f"Frames available      : {len(all_ids)}")
    print(f"Frames processed      : {len(ids)}")
    print(f"Selected figures dir  : {figdir}")
    print(f"Summary CSV           : {tabledir / 'selected_statistics_summary.csv'}")


if __name__ == "__main__":
    main()
