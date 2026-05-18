#!/usr/bin/env python3
from pathlib import Path
import argparse

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas


def parse_args():
    ap = argparse.ArgumentParser(description="Simple stable ROI viewer")
    ap.add_argument("--root", required=True, help="Folder containing roi_images/ and roi_points/")
    ap.add_argument("--sample-id", default="", help="Start from sample id like 000000_00")
    ap.add_argument("--index", type=int, default=0, help="Start index")
    ap.add_argument("--random", action="store_true", help="Start from random sample")
    ap.add_argument("--save-dir", default="", help="Directory to save screenshots")
    ap.add_argument("--q-low", type=float, default=3.0, help="Low percentile for box")
    ap.add_argument("--q-high", type=float, default=97.0, help="High percentile for box")
    ap.add_argument("--box-pad", type=float, default=0.02, help="Extra padding in meters")
    ap.add_argument("--z-filter-percentile", type=float, default=8.0,
                    help="Ignore lowest Z percentile for box estimation")
    ap.add_argument("--point-size", type=float, default=8.0)
    ap.add_argument("--dpi", type=int, default=140)
    ap.add_argument("--elev", type=float, default=18.0)
    ap.add_argument("--azim", type=float, default=-62.0)
    return ap.parse_args()


def robust_mono_to_uint8(img, p_low=1.0, p_high=99.5, use_log=True):
    x = img.astype(np.float32)
    vals = x[np.isfinite(x)]
    if vals.size == 0:
        return np.zeros_like(img, dtype=np.uint8)

    lo, hi = np.percentile(vals, [p_low, p_high])
    if hi <= lo + 1e-6:
        return np.zeros_like(img, dtype=np.uint8)

    x = np.clip(x, lo, hi) - lo
    if use_log:
        x = np.log1p(x)

    x -= x.min()
    mx = x.max()
    if mx > 1e-6:
        x /= mx
    else:
        x[:] = 0.0

    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def load_roi_display_image(img_path: Path):
    img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")

    if img.ndim == 2:
        if img.dtype == np.uint16:
            img8 = robust_mono_to_uint8(img)
        else:
            img8 = img.astype(np.uint8)
        return img8, "gray"

    if img.ndim == 3 and img.shape[2] == 3:
        if img.dtype == np.uint16:
            chans = [robust_mono_to_uint8(img[:, :, c]) for c in range(3)]
            img8 = np.stack(chans, axis=2)
        else:
            img8 = img.astype(np.uint8)
        return cv2.cvtColor(img8, cv2.COLOR_BGR2RGB), None

    raise ValueError(f"Unsupported image shape: {img.shape}")


def gather_sample_ids(root: Path):
    img_dir = root / "roi_images"
    pts_dir = root / "roi_points"

    if not img_dir.is_dir() or not pts_dir.is_dir():
        raise FileNotFoundError(f"Expected:\n  {img_dir}\n  {pts_dir}")

    img_ids = {p.stem.replace("roi_", "", 1) for p in img_dir.glob("roi_*.png")}
    pts_ids = {p.stem.replace("pts_", "", 1) for p in pts_dir.glob("pts_*.npz")}
    sample_ids = sorted(img_ids.intersection(pts_ids))

    if not sample_ids:
        raise RuntimeError("No matching roi_images / roi_points pairs found")

    return sample_ids


def filter_points_for_box(pts: np.ndarray, z_filter_percentile: float):
    if pts.shape[0] == 0:
        return pts
    z_thr = np.percentile(pts[:, 2], z_filter_percentile)
    keep = pts[:, 2] >= z_thr
    pts_f = pts[keep]
    if pts_f.shape[0] < 10:
        return pts
    return pts_f


def estimate_box_extents(pts: np.ndarray, q_low: float, q_high: float, pad: float):
    lo = np.percentile(pts, q_low, axis=0).astype(np.float32)
    hi = np.percentile(pts, q_high, axis=0).astype(np.float32)
    lo -= pad
    hi += pad
    center = 0.5 * (lo + hi)
    return center, lo, hi


def box_corners_from_extents(lo, hi):
    x0, y0, z0 = lo
    x1, y1, z1 = hi
    return np.array([
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ], dtype=np.float32)


def draw_3d_box(ax, corners, color="crimson", lw=2.0):
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        ax.plot(
            [corners[i, 0], corners[j, 0]],
            [corners[i, 1], corners[j, 1]],
            [corners[i, 2], corners[j, 2]],
            color=color, lw=lw
        )


def set_axes_equal(ax, pts, corners):
    all_xyz = np.vstack([pts, corners])
    mins = np.min(all_xyz, axis=0)
    maxs = np.max(all_xyz, axis=0)
    mids = 0.5 * (mins + maxs)
    radius = 0.5 * max(maxs - mins)
    radius = max(radius, 0.25)

    ax.set_xlim(mids[0] - radius, mids[0] + radius)
    ax.set_ylim(mids[1] - radius, mids[1] + radius)
    ax.set_zlim(mids[2] - radius, mids[2] + radius)


def render_sample(root: Path, sample_id: str, idx: int, total: int, args):
    img_path = root / "roi_images" / f"roi_{sample_id}.png"
    pts_path = root / "roi_points" / f"pts_{sample_id}.npz"

    roi_img, cmap = load_roi_display_image(img_path)
    data = np.load(pts_path)
    pts = data["pts"].astype(np.float32)

    pts_box = filter_points_for_box(pts, args.z_filter_percentile)
    center, lo, hi = estimate_box_extents(pts_box, args.q_low, args.q_high, args.box_pad)
    corners = box_corners_from_extents(lo, hi)

    colors = pts[:, 2]

    fig = Figure(figsize=(7.0, 8.6), dpi=args.dpi)
    canvas = FigureCanvas(fig)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.5], hspace=0.16)

    ax_img = fig.add_subplot(gs[0, 0])
    ax_3d = fig.add_subplot(gs[1, 0], projection="3d")

    if cmap is None:
        ax_img.imshow(roi_img)
    else:
        ax_img.imshow(roi_img, cmap=cmap)

    ax_img.set_title(f"ROI signal crop | {sample_id} | {idx + 1}/{total}", fontsize=14, pad=8)
    ax_img.axis("off")

    ax_3d.scatter(
        pts[:, 0], pts[:, 1], pts[:, 2],
        c=colors, cmap="viridis", s=args.point_size, alpha=0.95
    )
    draw_3d_box(ax_3d, corners, color="crimson", lw=2.0)
    ax_3d.scatter([center[0]], [center[1]], [center[2]], color="black", s=28, marker="x")

    ax_3d.set_xlabel("X (m)", fontsize=12, labelpad=8)
    ax_3d.set_ylabel("Y (m)", fontsize=12, labelpad=8)
    ax_3d.set_zlabel("Z (m)", fontsize=12, labelpad=8)
    ax_3d.view_init(elev=args.elev, azim=args.azim)
    set_axes_equal(ax_3d, pts, corners)

    canvas.draw()
    buf = np.asarray(canvas.buffer_rgba())[:, :, :3]
    return cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)


def main():
    args = parse_args()
    root = Path(args.root)
    sample_ids = gather_sample_ids(root)

    if args.sample_id:
        if args.sample_id not in sample_ids:
            raise ValueError(f"Sample id '{args.sample_id}' not found")
        idx = sample_ids.index(args.sample_id)
    elif args.random:
        idx = int(np.random.randint(0, len(sample_ids)))
    else:
        idx = int(np.clip(args.index, 0, len(sample_ids) - 1))

    save_dir = Path(args.save_dir) if args.save_dir else (root / "viz")
    window_name = "ROI Viewer"

    print(f"[INFO] Total samples: {len(sample_ids)}")
    print("[INFO] Controls: n/d=next, p/a=prev, s=save, q/Esc=quit")

    while True:
        sample_id = sample_ids[idx]
        frame = render_sample(root, sample_id, idx, len(sample_ids), args)
        cv2.imshow(window_name, frame)
        print(f"[INFO] Showing {sample_id} ({idx + 1}/{len(sample_ids)})")

        key = cv2.waitKeyEx(0)

        if key in [ord("q"), 27]:
            break
        elif key in [ord("n"), ord("d")]:
            idx = (idx + 1) % len(sample_ids)
        elif key in [ord("p"), ord("a")]:
            idx = (idx - 1) % len(sample_ids)
        elif key == ord("s"):
            save_dir.mkdir(parents=True, exist_ok=True)
            out_path = save_dir / f"viz_{sample_id}.png"
            cv2.imwrite(str(out_path), frame)
            print(f"[INFO] Saved: {out_path}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
