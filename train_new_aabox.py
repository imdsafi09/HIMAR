#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import numpy as np
import cv2

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# -------------------------
# utils
# -------------------------
def read_manifest(path: Path):
    items = []
    with open(path, "r") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                items.append(json.loads(ln))
    if not items:
        raise RuntimeError(f"Empty manifest: {path}")
    return items


def load_mono16(path: Path) -> np.ndarray:
    img16 = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img16 is None:
        raise RuntimeError(f"Failed to read: {path}")
    if img16.dtype != np.uint16:
        img16 = img16.astype(np.uint16)
    return img16


def pad_or_resize_1chw(img_1chw: torch.Tensor, out_h: int, out_w: int, mode: str = "pad"):
    if img_1chw.ndim != 3 or img_1chw.shape[0] != 1:
        raise ValueError(f"Expected [1,H,W], got {tuple(img_1chw.shape)}")

    _, H, W = img_1chw.shape
    mode = (mode or "pad").lower()

    if mode == "resize":
        x = img_1chw.unsqueeze(0)
        x = F.interpolate(x, size=(out_h, out_w), mode="bilinear", align_corners=False)
        return x.squeeze(0)

    pad_h = max(0, out_h - H)
    pad_w = max(0, out_w - W)
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    x = F.pad(img_1chw, (left, right, top, bottom), value=0.0)

    _, H2, W2 = x.shape
    if H2 > out_h:
        y0 = (H2 - out_h) // 2
        x = x[:, y0:y0 + out_h, :]
    if W2 > out_w:
        x0 = (W2 - out_w) // 2
        x = x[:, :, x0:x0 + out_w]
    return x


def robust_extent(pts: np.ndarray, q_lo: float = 5.0, q_hi: float = 95.0) -> np.ndarray:
    if pts.shape[0] == 0:
        return np.ones((3,), dtype=np.float32)
    lo = np.percentile(pts, q_lo, axis=0)
    hi = np.percentile(pts, q_hi, axis=0)
    ext = (hi - lo).astype(np.float32)
    return np.clip(ext, 1e-3, None)


def choose_point_indices_mixed(pts: np.ndarray, K: int) -> np.ndarray:
    """
    Mixed sampling:
      - always keep a few geometric extremes
      - fill remaining slots randomly
    """
    N = int(pts.shape[0])
    if N <= 0:
        return np.zeros((K,), dtype=np.int64)

    if N == 1:
        return np.zeros((K,), dtype=np.int64)

    extreme = set()
    for a in range(min(3, pts.shape[1])):
        extreme.add(int(np.argmin(pts[:, a])))
        extreme.add(int(np.argmax(pts[:, a])))

    extreme = np.array(sorted(extreme), dtype=np.int64)

    if N >= K:
        need = max(0, K - len(extreme))
        if need > 0:
            remain = np.setdiff1d(np.arange(N, dtype=np.int64), extreme, assume_unique=False)
            if len(remain) >= need:
                rnd = np.random.choice(remain, size=need, replace=False)
            else:
                rnd = np.random.choice(np.arange(N, dtype=np.int64), size=need, replace=False)
            idx = np.concatenate([extreme, rnd], axis=0)
        else:
            idx = extreme[:K]
        np.random.shuffle(idx)
        return idx.astype(np.int64)

    pad = K - N
    extra = np.random.choice(np.arange(N, dtype=np.int64), size=pad, replace=True)
    idx = np.concatenate([np.arange(N, dtype=np.int64), extra], axis=0)
    np.random.shuffle(idx)
    return idx.astype(np.int64)


def sample_points_centered(pts: np.ndarray, K: int):
    """
    Returns:
      pts_centered: [K,3]
      pts_mean: [3]
      roi_scale: scalar
    """
    if pts.shape[0] <= 0:
        pts_mean = np.zeros((3,), dtype=np.float32)
        roi_scale = np.float32(1.0)
        return np.zeros((K, 3), dtype=np.float32), pts_mean, roi_scale

    pts = pts.astype(np.float32)
    pts_mean = pts.mean(axis=0).astype(np.float32)
    idx = choose_point_indices_mixed(pts, K)
    out = pts[idx].astype(np.float32)
    out = out - pts_mean[None, :]

    ext = robust_extent(pts)
    roi_scale = np.float32(max(float(np.max(ext)), 1e-3))
    return out, pts_mean, roi_scale


def augment_image01(img01: np.ndarray, gain: float = 0.10, bias: float = 0.05, gamma: float = 0.10) -> np.ndarray:
    out = img01.astype(np.float32, copy=True)

    if gain > 0:
        g = np.random.uniform(1.0 - gain, 1.0 + gain)
        out *= g

    if bias > 0:
        b = np.random.uniform(-bias, bias)
        out += b

    if gamma > 0:
        gm = np.random.uniform(1.0 - gamma, 1.0 + gamma)
        gm = max(gm, 1e-3)
        out = np.power(np.clip(out, 0.0, 1.0), gm)

    return np.clip(out, 0.0, 1.0)


def augment_points_centered(pts: np.ndarray, jitter_std: float = 0.01, drop_prob: float = 0.05) -> np.ndarray:
    out = pts.astype(np.float32, copy=True)

    if jitter_std > 0:
        out += np.random.normal(0.0, jitter_std, size=out.shape).astype(np.float32)

    if drop_prob > 0:
        mask = (np.random.rand(out.shape[0]) > drop_prob)
        if np.sum(mask) >= max(32, out.shape[0] // 8):
            kept = out[mask]
            idx = np.random.choice(len(kept), size=out.shape[0], replace=(len(kept) < out.shape[0]))
            out = kept[idx]

    return out.astype(np.float32)


def split_items(items, val_ratio=0.1, seed=0):
    n = len(items)
    if n <= 1 or val_ratio <= 0:
        return items, []

    idx = np.arange(n)
    rng = np.random.RandomState(seed)
    rng.shuffle(idx)

    n_val = int(round(n * val_ratio))
    n_val = max(1, min(n - 1, n_val))

    val_idx = set(idx[:n_val].tolist())
    train_items = [items[i] for i in range(n) if i not in val_idx]
    val_items = [items[i] for i in range(n) if i in val_idx]
    return train_items, val_items


def make_norm2d(num_channels: int, kind: str = "gn", gn_groups: int = 16):
    kind = (kind or "gn").lower()
    if kind == "none":
        return nn.Identity()
    if kind == "bn":
        return nn.BatchNorm2d(num_channels)
    if kind == "in":
        return nn.InstanceNorm2d(num_channels, affine=True, track_running_stats=False)
    g = min(gn_groups, num_channels)
    while g > 1 and (num_channels % g) != 0:
        g -= 1
    return nn.GroupNorm(g, num_channels)


# -------------------------
# geometry
# -------------------------
def decode_center_abs(center_res_norm: torch.Tensor, pts_mean: torch.Tensor, roi_scale: torch.Tensor) -> torch.Tensor:
    return center_res_norm * roi_scale + pts_mean


def decode_size_abs(size_log_norm: torch.Tensor, roi_scale: torch.Tensor) -> torch.Tensor:
    size_log_norm = torch.clamp(size_log_norm, min=-6.0, max=6.0)
    return torch.exp(size_log_norm) * roi_scale


def aabox_iou_3d(center1: torch.Tensor, size1: torch.Tensor, center2: torch.Tensor, size2: torch.Tensor) -> torch.Tensor:
    size1 = torch.clamp(size1, min=1e-6)
    size2 = torch.clamp(size2, min=1e-6)

    min1 = center1 - 0.5 * size1
    max1 = center1 + 0.5 * size1
    min2 = center2 - 0.5 * size2
    max2 = center2 + 0.5 * size2

    inter_min = torch.maximum(min1, min2)
    inter_max = torch.minimum(max1, max2)
    inter_sz = torch.clamp(inter_max - inter_min, min=0.0)
    inter_vol = inter_sz[:, 0] * inter_sz[:, 1] * inter_sz[:, 2]

    vol1 = size1[:, 0] * size1[:, 1] * size1[:, 2]
    vol2 = size2[:, 0] * size2[:, 1] * size2[:, 2]

    union = torch.clamp(vol1 + vol2 - inter_vol, min=1e-6)
    return inter_vol / union


# -------------------------
# model
# -------------------------
class SmallImageEncoder(nn.Module):
    def __init__(self, out_dim=128, norm_kind="gn", gn_groups=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            make_norm2d(16, norm_kind, gn_groups),
            nn.ReLU(inplace=True),

            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            make_norm2d(32, norm_kind, gn_groups),
            nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            make_norm2d(64, norm_kind, gn_groups),
            nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            make_norm2d(128, norm_kind, gn_groups),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.fc = nn.Sequential(
            nn.Linear(128, out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = self.net(x)
        x = x.flatten(1)
        return self.fc(x)


class PointNetLite(nn.Module):
    def __init__(self, out_dim=128, dropout=0.10):
        super().__init__()
        self.mlp1 = nn.Sequential(
            nn.Linear(3, 64),
            nn.ReLU(inplace=True),

            nn.Linear(64, 128),
            nn.ReLU(inplace=True),

            nn.Linear(128, 256),
            nn.ReLU(inplace=True),
        )
        self.fc = nn.Sequential(
            nn.Linear(256, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )

    def forward(self, pts):
        x = self.mlp1(pts)         # [B,K,256]
        x, _ = torch.max(x, dim=1) # [B,256]
        return self.fc(x)


class FusedAABoxRegressor(nn.Module):
    """
    Predicts:
      center_res_norm: normalized residual center relative to ROI point mean
      size_log_norm:   log(size / roi_scale)
    """
    def __init__(self, feat_dim=128, norm_kind="gn", gn_groups=16, dropout=0.10):
        super().__init__()
        self.img_enc = SmallImageEncoder(out_dim=feat_dim, norm_kind=norm_kind, gn_groups=gn_groups)
        self.pt_enc = PointNetLite(out_dim=feat_dim, dropout=dropout)

        self.shared = nn.Sequential(
            nn.Linear(2 * feat_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),

            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
        )
        self.head_center_res = nn.Linear(128, 3)
        self.head_size_log = nn.Linear(128, 3)

    def forward(self, img, pts):
        fi = self.img_enc(img)
        fp = self.pt_enc(pts)
        h = self.shared(torch.cat([fi, fp], dim=1))
        center_res_norm = self.head_center_res(h)
        size_log_norm = self.head_size_log(h)
        return center_res_norm, size_log_norm


# -------------------------
# dataset
# -------------------------
class InstanceDataset(Dataset):
    def __init__(
        self,
        data_root: Path,
        items,
        K: int,
        img_h: int,
        img_w: int,
        img_mode: str,
        train: bool = False,
        point_jitter_std: float = 0.01,
        point_drop_prob: float = 0.05,
        img_gain: float = 0.10,
        img_bias: float = 0.05,
        img_gamma: float = 0.10,
    ):
        self.root = Path(data_root)
        self.items = list(items)
        self.K = int(K)
        self.img_h = int(img_h)
        self.img_w = int(img_w)
        self.img_mode = str(img_mode)
        self.train = bool(train)

        self.point_jitter_std = float(point_jitter_std)
        self.point_drop_prob = float(point_drop_prob)
        self.img_gain = float(img_gain)
        self.img_bias = float(img_bias)
        self.img_gamma = float(img_gamma)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        roi_img_path = self.root / it["roi_image"]
        roi_pts_path = self.root / it["roi_points"]

        npz = np.load(roi_pts_path)
        pts_roi = npz["pts"].astype(np.float32)

        if "center_gt" in npz.files:
            center_gt = npz["center_gt"].astype(np.float32)
        else:
            center_gt = npz["center"].astype(np.float32)

        if "size" in npz.files:
            size_gt = np.clip(npz["size"].astype(np.float32), 1e-3, None)
        else:
            size_gt = robust_extent(pts_roi)

        roi16 = load_mono16(roi_img_path)
        maxv = float(np.max(roi16))
        roi01 = (roi16.astype(np.float32) / maxv) if maxv > 1e-6 else roi16.astype(np.float32)

        if self.train:
            roi01 = augment_image01(
                roi01,
                gain=self.img_gain,
                bias=self.img_bias,
                gamma=self.img_gamma,
            )

        img_t = torch.from_numpy(roi01[None, ...].astype(np.float32))
        img_t = pad_or_resize_1chw(img_t, self.img_h, self.img_w, self.img_mode)

        pts_centered, pts_mean, roi_scale = sample_points_centered(pts_roi, self.K)

        if self.train:
            pts_centered = augment_points_centered(
                pts_centered,
                jitter_std=self.point_jitter_std,
                drop_prob=self.point_drop_prob,
            )

        center_res_norm_gt = (center_gt - pts_mean) / max(float(roi_scale), 1e-6)
        size_log_norm_gt = np.log(np.clip(size_gt / max(float(roi_scale), 1e-6), 1e-6, None))

        pts_t = torch.from_numpy(pts_centered.astype(np.float32))
        center_res_t = torch.from_numpy(center_res_norm_gt.astype(np.float32))
        size_log_t = torch.from_numpy(size_log_norm_gt.astype(np.float32))

        pts_mean_t = torch.from_numpy(pts_mean.astype(np.float32))
        roi_scale_t = torch.tensor([roi_scale], dtype=torch.float32)

        center_gt_t = torch.from_numpy(center_gt.astype(np.float32))
        size_gt_t = torch.from_numpy(size_gt.astype(np.float32))

        return img_t, pts_t, center_res_t, size_log_t, pts_mean_t, roi_scale_t, center_gt_t, size_gt_t


def collate_fn(batch):
    img, pts, c_res, s_log, pts_mean, roi_scale, c_gt, s_gt = zip(*batch)
    return (
        torch.stack(img, dim=0),
        torch.stack(pts, dim=0),
        torch.stack(c_res, dim=0),
        torch.stack(s_log, dim=0),
        torch.stack(pts_mean, dim=0),
        torch.stack(roi_scale, dim=0),
        torch.stack(c_gt, dim=0),
        torch.stack(s_gt, dim=0),
    )


# -------------------------
# train/eval
# -------------------------
@torch.no_grad()
def evaluate(model, dl, device, args):
    model.eval()

    loss_sum = 0.0
    loss_center_sum = 0.0
    loss_size_sum = 0.0
    loss_iou_sum = 0.0

    center_mae_sum = 0.0
    size_mae_sum = 0.0
    iou_sum = 0.0
    n = 0

    for imgs, pts, c_res_gt, s_log_gt, pts_mean, roi_scale, c_gt, s_gt in dl:
        imgs = imgs.to(device, non_blocking=True)
        pts = pts.to(device, non_blocking=True)
        c_res_gt = c_res_gt.to(device, non_blocking=True)
        s_log_gt = s_log_gt.to(device, non_blocking=True)
        pts_mean = pts_mean.to(device, non_blocking=True)
        roi_scale = roi_scale.to(device, non_blocking=True)
        c_gt = c_gt.to(device, non_blocking=True)
        s_gt = s_gt.to(device, non_blocking=True)

        c_res_pred, s_log_pred = model(imgs, pts)

        c_abs_pred = decode_center_abs(c_res_pred, pts_mean, roi_scale)
        s_abs_pred = decode_size_abs(s_log_pred, roi_scale)

        loss_center = F.smooth_l1_loss(c_res_pred, c_res_gt)
        loss_size = F.smooth_l1_loss(s_log_pred, s_log_gt)
        iou = aabox_iou_3d(c_abs_pred, s_abs_pred, c_gt, s_gt)
        loss_iou = 1.0 - iou.mean()

        loss = (
            args.w_center * loss_center
            + args.w_size * loss_size
            + args.w_iou * loss_iou
        )

        bs = imgs.size(0)
        loss_sum += float(loss.item()) * bs
        loss_center_sum += float(loss_center.item()) * bs
        loss_size_sum += float(loss_size.item()) * bs
        loss_iou_sum += float(loss_iou.item()) * bs

        center_mae_sum += float(torch.abs(c_abs_pred - c_gt).mean().item()) * bs
        size_mae_sum += float(torch.abs(s_abs_pred - s_gt).mean().item()) * bs
        iou_sum += float(iou.mean().item()) * bs
        n += bs

    if n == 0:
        return None

    return {
        "loss": loss_sum / n,
        "loss_center": loss_center_sum / n,
        "loss_size": loss_size_sum / n,
        "loss_iou": loss_iou_sum / n,
        "center_mae": center_mae_sum / n,
        "size_mae": size_mae_sum / n,
        "iou3d": iou_sum / n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-ckpt", required=True)

    ap.add_argument("--val-manifest", default=None)
    ap.add_argument("--val-ratio", type=float, default=0.10)

    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=1e-4)

    ap.add_argument("--K", type=int, default=1024)
    ap.add_argument("--img-h", type=int, default=96)
    ap.add_argument("--img-w", type=int, default=96)
    ap.add_argument("--img-mode", choices=["pad", "resize"], default="pad")

    ap.add_argument("--norm", default="gn", choices=["gn", "bn", "in", "none"])
    ap.add_argument("--gn-groups", type=int, default=16)
    ap.add_argument("--feat-dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.10)

    ap.add_argument("--point-jitter-std", type=float, default=0.01)
    ap.add_argument("--point-drop-prob", type=float, default=0.05)
    ap.add_argument("--img-gain", type=float, default=0.10)
    ap.add_argument("--img-bias", type=float, default=0.05)
    ap.add_argument("--img-gamma", type=float, default=0.10)

    ap.add_argument("--w-center", type=float, default=1.0)
    ap.add_argument("--w-size", type=float, default=0.5)
    ap.add_argument("--w-iou", type=float, default=1.0)

    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)

    args = ap.parse_args()

    if args.seed > 0:
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = torch.device(
        "cuda" if (args.device.lower() == "cuda" and torch.cuda.is_available()) else "cpu"
    )

    all_items = read_manifest(Path(args.manifest))
    if args.val_manifest:
        train_items = all_items
        val_items = read_manifest(Path(args.val_manifest))
    else:
        train_items, val_items = split_items(all_items, val_ratio=args.val_ratio, seed=args.seed)

    train_ds = InstanceDataset(
        data_root=Path(args.data_root),
        items=train_items,
        K=args.K,
        img_h=args.img_h,
        img_w=args.img_w,
        img_mode=args.img_mode,
        train=True,
        point_jitter_std=args.point_jitter_std,
        point_drop_prob=args.point_drop_prob,
        img_gain=args.img_gain,
        img_bias=args.img_bias,
        img_gamma=args.img_gamma,
    )

    val_ds = InstanceDataset(
        data_root=Path(args.data_root),
        items=val_items,
        K=args.K,
        img_h=args.img_h,
        img_w=args.img_w,
        img_mode=args.img_mode,
        train=False,
    ) if len(val_items) > 0 else None

    dl_train = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_fn,
        drop_last=False,
    )

    dl_val = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
        collate_fn=collate_fn,
        drop_last=False,
    ) if val_ds is not None else None

    model = FusedAABoxRegressor(
        feat_dim=args.feat_dim,
        norm_kind=args.norm,
        gn_groups=args.gn_groups,
        dropout=args.dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs))

    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    best_ckpt = out_ckpt.with_name(out_ckpt.stem + "_best" + out_ckpt.suffix)

    best_score = -1.0

    for ep in range(1, args.epochs + 1):
        model.train()

        loss_sum = 0.0
        loss_center_sum = 0.0
        loss_size_sum = 0.0
        loss_iou_sum = 0.0
        n = 0

        for imgs, pts, c_res_gt, s_log_gt, pts_mean, roi_scale, c_gt, s_gt in dl_train:
            imgs = imgs.to(device, non_blocking=True)
            pts = pts.to(device, non_blocking=True)
            c_res_gt = c_res_gt.to(device, non_blocking=True)
            s_log_gt = s_log_gt.to(device, non_blocking=True)
            pts_mean = pts_mean.to(device, non_blocking=True)
            roi_scale = roi_scale.to(device, non_blocking=True)
            c_gt = c_gt.to(device, non_blocking=True)
            s_gt = s_gt.to(device, non_blocking=True)

            c_res_pred, s_log_pred = model(imgs, pts)

            c_abs_pred = decode_center_abs(c_res_pred, pts_mean, roi_scale)
            s_abs_pred = decode_size_abs(s_log_pred, roi_scale)

            loss_center = F.smooth_l1_loss(c_res_pred, c_res_gt)
            loss_size = F.smooth_l1_loss(s_log_pred, s_log_gt)
            iou = aabox_iou_3d(c_abs_pred, s_abs_pred, c_gt, s_gt)
            loss_iou = 1.0 - iou.mean()

            loss = (
                args.w_center * loss_center
                + args.w_size * loss_size
                + args.w_iou * loss_iou
            )

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()

            bs = imgs.size(0)
            loss_sum += float(loss.item()) * bs
            loss_center_sum += float(loss_center.item()) * bs
            loss_size_sum += float(loss_size.item()) * bs
            loss_iou_sum += float(loss_iou.item()) * bs
            n += bs

        scheduler.step()

        train_loss = loss_sum / max(1, n)
        train_center = loss_center_sum / max(1, n)
        train_size = loss_size_sum / max(1, n)
        train_iou_loss = loss_iou_sum / max(1, n)

        msg = (
            f"epoch {ep:03d}/{args.epochs}  "
            f"lr={opt.param_groups[0]['lr']:.2e}  "
            f"train_loss={train_loss:.6f}  "
            f"center={train_center:.6f}  "
            f"size={train_size:.6f}  "
            f"iou_loss={train_iou_loss:.6f}"
        )

        val_metrics = evaluate(model, dl_val, device, args) if dl_val is not None else None
        if val_metrics is not None:
            msg += (
                f"  | val_loss={val_metrics['loss']:.6f}"
                f"  val_iou3d={val_metrics['iou3d']:.4f}"
                f"  val_center_mae={val_metrics['center_mae']:.4f}"
                f"  val_size_mae={val_metrics['size_mae']:.4f}"
            )

            if val_metrics["iou3d"] > best_score:
                best_score = val_metrics["iou3d"]
                ckpt = {
                    "task": "aabox_residual",
                    "feat_dim": int(args.feat_dim),
                    "norm": args.norm,
                    "gn_groups": int(args.gn_groups),
                    "dropout": float(args.dropout),
                    "K": int(args.K),
                    "img_h": int(args.img_h),
                    "img_w": int(args.img_w),
                    "img_mode": args.img_mode,
                    "target": "center_residual_norm + size_log_norm",
                    "best_val_iou3d": float(best_score),
                    "model": model.state_dict(),
                }
                torch.save(ckpt, best_ckpt)
                msg += "  [best]"
        print(msg)

    final_ckpt = {
        "task": "aabox_residual",
        "feat_dim": int(args.feat_dim),
        "norm": args.norm,
        "gn_groups": int(args.gn_groups),
        "dropout": float(args.dropout),
        "K": int(args.K),
        "img_h": int(args.img_h),
        "img_w": int(args.img_w),
        "img_mode": args.img_mode,
        "target": "center_residual_norm + size_log_norm",
        "best_val_iou3d": float(best_score) if best_score >= 0 else None,
        "model": model.state_dict(),
    }
    torch.save(final_ckpt, out_ckpt)
    print(f"[DONE] saved last: {out_ckpt}")
    if best_score >= 0:
        print(f"[DONE] saved best: {best_ckpt}  (val_iou3d={best_score:.4f})")


if __name__ == "__main__":
    main()
