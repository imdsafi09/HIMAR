#!/usr/bin/env python3
"""
YOLO26 + SAHI (Off / Gated / On) video inference with hard-frame logging.

Modes:
  --sahi off    : YOLO-only (no SAHI init, no SAHI calls)
  --sahi gated  : YOLO gate; run SAHI only when gate is not confident enough
  --sahi on     : SAHI always on ROI frames

Outputs:
  - CSV per-frame log
  - Summary TXT
  - Optional saved hard frames
  - Optional saved annotated video
"""

from ultralytics import YOLO
import cv2 as cv
import torch
import time
import random
import numpy as np
import csv
from pathlib import Path
from datetime import datetime
import argparse


# -------------------------
# Drawing
# -------------------------
def draw_text_with_background(
    image, text, position,
    font=cv.FONT_HERSHEY_SIMPLEX, font_scale=0.6,
    text_color=(255, 255, 255), bg_color=(0, 0, 0),
    thickness=1, alpha=0.6
):
    text_size = cv.getTextSize(text, font, font_scale, thickness)[0]
    x, y = position
    box_coords = ((x, y), (x + text_size[0] + 6, y - text_size[1] - 10))
    overlay = image.copy()
    cv.rectangle(overlay, box_coords[0], box_coords[1], bg_color, -1)
    cv.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
    cv.putText(image, text, (x + 3, y - 5), font, font_scale, text_color, thickness, cv.LINE_AA)


# -------------------------
# Auto ROI detection (panorama band)
# -------------------------
def auto_find_panorama_band(frame_bgr, row_energy_thresh, min_band_h, pad_y):
    gray = cv.cvtColor(frame_bgr, cv.COLOR_BGR2GRAY)
    row_energy = gray.mean(axis=1)
    mask = row_energy > row_energy_thresh
    if not np.any(mask):
        return None

    idx = np.where(mask)[0]
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    best = max(runs, key=lambda r: r.size)
    y0 = int(best[0])
    y1 = int(best[-1] + 1)
    if (y1 - y0) < min_band_h:
        return None

    y0 = max(0, y0 - pad_y)
    y1 = min(frame_bgr.shape[0], y1 + pad_y)
    return y0, y1


def preprocess_roi_to_training_domain(roi_bgr, target_w, target_h, force_grayscale):
    roi_resized = cv.resize(roi_bgr, (target_w, target_h), interpolation=cv.INTER_AREA)
    if force_grayscale:
        g = cv.cvtColor(roi_resized, cv.COLOR_BGR2GRAY)
        roi_resized = cv.cvtColor(g, cv.COLOR_GRAY2BGR)
    return roi_resized


# -------------------------
# Detection wrappers
# -------------------------
def yolo_predict(model: YOLO, roi_resized_bgr, device_str, conf=0.10, iou=0.50):
    results = model.predict(
        roi_resized_bgr,
        device=device_str,
        stream=False,
        verbose=False,
        conf=conf,
        iou=iou
    )
    dets = []
    for r in results:
        if r.boxes is None:
            continue
        for b in r.boxes:
            cls_id = int(b.cls[0])
            score = float(b.conf[0])
            x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
            dets.append((cls_id, score, x1, y1, x2, y2))
    return dets


def sahi_predict(
    roi_resized_bgr,
    sahi_model,
    get_sliced_prediction_fn,
    slice_h,
    slice_w,
    overlap_h,
    overlap_w,
):
    pred = get_sliced_prediction_fn(
        image=roi_resized_bgr,
        detection_model=sahi_model,
        slice_height=slice_h,
        slice_width=slice_w,
        overlap_height_ratio=overlap_h,
        overlap_width_ratio=overlap_w,
    )
    dets = []
    for op in pred.object_prediction_list:
        cls_id = int(op.category.id)
        score = float(op.score.value)
        bb = op.bbox
        dets.append((cls_id, score, float(bb.minx), float(bb.miny), float(bb.maxx), float(bb.maxy)))
    return dets


# -------------------------
# Stats + Gate + Hardness
# -------------------------
def det_stats_person(dets, person_cls):
    count = 0
    max_conf = 0.0
    min_h = float("inf")
    for (cls_id, conf, x1, y1, x2, y2) in dets:
        if cls_id != person_cls:
            continue
        count += 1
        max_conf = max(max_conf, conf)
        h = max(0.0, (y2 - y1))
        min_h = min(min_h, h)
    if count == 0:
        min_h = float("inf")
    return count, max_conf, min_h


def gate_says_skip_sahi(dets_gate, person_cls, gate_conf, gate_min_det):
    n = 0
    for (cls_id, conf, *_xyxy) in dets_gate:
        if cls_id == person_cls and conf >= gate_conf:
            n += 1
            if n >= gate_min_det:
                return True
    return False


def compute_hardness(
    gate_person_count, gate_max_conf, gate_min_h_px, roi_std,
    hard_if_no_det, hard_maxconf_lt, hard_minh_lt_px, hard_roi_std_lt, hard_score_threshold
):
    score = 0
    reasons = []

    if hard_if_no_det and gate_person_count == 0:
        score += 1
        reasons.append("yolo_no_det")

    if gate_max_conf < hard_maxconf_lt:
        score += 1
        reasons.append("yolo_low_conf")

    if gate_min_h_px != float("inf") and gate_min_h_px < hard_minh_lt_px:
        score += 1
        reasons.append("tiny_bbox_h")

    if roi_std < hard_roi_std_lt:
        score += 1
        reasons.append("low_roi_contrast")

    is_hard = score >= hard_score_threshold
    return score, is_hard, reasons


# -------------------------
# Drawing detections back to full frame
# -------------------------
def draw_detections_on_frame(
    frame_bgr,
    dets_roi_resized,
    roi_shape, y0, y1,
    target_w, target_h,
    person_cls,
    color, text_color
):
    H, W = frame_bgr.shape[:2]
    roi_h, roi_w = roi_shape

    sx = roi_w / float(target_w)
    sy = roi_h / float(target_h)

    n_person = 0
    for (cls_id, conf, x1, y1r, x2, y2r) in dets_roi_resized:
        if cls_id != person_cls:
            continue

        rx1 = int(round(x1 * sx))
        ry1 = int(round(y1r * sy))
        rx2 = int(round(x2 * sx))
        ry2 = int(round(y2r * sy))

        fx1 = max(0, min(W - 1, rx1))
        fx2 = max(0, min(W - 1, rx2))
        fy1 = max(0, min(H - 1, ry1 + y0))
        fy2 = max(0, min(H - 1, ry2 + y0))

        cv.rectangle(frame_bgr, (fx1, fy1), (fx2, fy2), color, 2)
        draw_text_with_background(
            frame_bgr,
            f"Person {conf:.2f}",
            (fx1, max(12, fy1 - 5)),
            text_color=text_color,
            bg_color=color,
            font_scale=0.5,
            thickness=1,
        )
        n_person += 1

    cv.rectangle(frame_bgr, (0, y0), (W - 1, y1 - 1), (80, 80, 80), 1)
    return n_person


# -------------------------
# CLI
# -------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="cuda:0", help="e.g., cuda:0 or cpu")
    ap.add_argument("--sahi", choices=["off", "gated", "on"], default="gated",
                    help="off=YOLO only, gated=YOLO gate then SAHI if needed, on=SAHI always")

    # Domain geometry
    ap.add_argument("--target-w", type=int, default=1024)
    ap.add_argument("--target-h", type=int, default=128)
    ap.add_argument("--force-grayscale", action="store_true")

    # SAHI knobs
    ap.add_argument("--sahi-conf", type=float, default=0.20)
    ap.add_argument("--slice-w", type=int, default=384)
    ap.add_argument("--slice-h", type=int, default=128)
    ap.add_argument("--overlap-w", type=float, default=0.22)
    ap.add_argument("--overlap-h", type=float, default=0.0)

    # Gate knobs (used only in gated mode)
    ap.add_argument("--gate-conf", type=float, default=0.35)
    ap.add_argument("--gate-min-det", type=int, default=1)

    # Hardness knobs
    ap.add_argument("--hard-score-th", type=int, default=1)
    ap.add_argument("--hard-no-det", action="store_true")
    ap.add_argument("--hard-maxconf-lt", type=float, default=0.30)
    ap.add_argument("--hard-minh-lt", type=float, default=12.0)
    ap.add_argument("--hard-roi-std-lt", type=float, default=8.0)

    # ROI band
    ap.add_argument("--row-energy-th", type=float, default=8.0)
    ap.add_argument("--min-band-h", type=int, default=60)
    ap.add_argument("--pad-y", type=int, default=6)

    # Display / output
    ap.add_argument("--no-view", action="store_true", help="Disable GUI for speed.")
    ap.add_argument("--save-video", action="store_true", help="Save annotated output video.")
    ap.add_argument("--out-dir", default="run_logs")
    ap.add_argument("--save-hard-frames", type=int, default=0, help="Save N hard frames. 0 disables.")
    ap.add_argument("--person-cls", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()

    # -------------------------
    # Device setup
    # -------------------------
    if args.device.startswith("cuda"):
        try:
            torch.cuda.set_device(int(args.device.split(":")[-1]))
        except Exception:
            pass

    # -------------------------
    # Outputs
    # -------------------------
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = out_root / f"hardframes_{run_id}_sahi-{args.sahi}.csv"
    summary_path = out_root / f"summary_{run_id}_sahi-{args.sahi}.txt"

    hard_frames_dir = out_root / f"hard_frames_{run_id}_sahi-{args.sahi}"
    if args.save_hard_frames > 0:
        hard_frames_dir.mkdir(parents=True, exist_ok=True)

    # -------------------------
    # Open video
    # -------------------------
    cap = cv.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"Error: Unable to open video file {args.video}")
        return 1

    # Optional writer
    writer = None
    out_video = None
    if args.save_video:
        fps_in = cap.get(cv.CAP_PROP_FPS)
        if fps_in <= 0:
            fps_in = 25.0
        w_in = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        h_in = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        out_video = out_root / f"annot_{run_id}_sahi-{args.sahi}.mp4"
        fourcc = cv.VideoWriter_fourcc(*"mp4v")
        writer = cv.VideoWriter(str(out_video), fourcc, fps_in, (w_in, h_in))
        print(f"[INFO] Saving annotated video -> {out_video}")

    # -------------------------
    # Load YOLO
    # -------------------------
    yolo = YOLO(args.weights)

    # -------------------------
    # Load SAHI ONLY if needed
    # -------------------------
    sahi_model = None
    get_sliced_prediction_fn = None
    if args.sahi in ("gated", "on"):
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction as _get_sliced_prediction

        get_sliced_prediction_fn = _get_sliced_prediction
        sahi_model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics",
            model_path=args.weights,
            confidence_threshold=args.sahi_conf,
            device=args.device,
        )

    # Hard guarantee: SAHI must not exist in off mode
    if args.sahi == "off":
        assert sahi_model is None and get_sliced_prediction_fn is None, "SAHI must be disabled in --sahi off"

    print(f"[INFO] SAHI mode={args.sahi} | sahi_model_initialized={sahi_model is not None}")

    # -------------------------
    # Display
    # -------------------------
    window_name = "Inference (YOLO/SAHI Off-Gated-On)"
    if not args.no_view:
        cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    RANDOM_COLOR = tuple(random.randint(0, 255) for _ in range(3))
    TEXT_COLOR = (173, 216, 230)

    # -------------------------
    # CSV logger
    # -------------------------
    csv_f = open(csv_path, "w", newline="", encoding="utf-8")
    csv_w = csv.writer(csv_f)
    csv_w.writerow([
        "frame_idx",
        "timestamp_sec",
        "roi_y0", "roi_y1",
        "mode_used",
        "gate_person_count", "gate_max_conf", "gate_min_h_px",
        "sahi_person_count", "sahi_max_conf", "sahi_min_h_px",
        "roi_mean", "roi_std",
        "hard_score", "is_hard",
        "hard_reasons",
        "fps_instant", "fps_avg"
    ])

    # -------------------------
    # FPS accounting
    # -------------------------
    p_time = time.time()
    fps_sum = 0.0
    frame_count = 0

    # -------------------------
    # Counters
    # -------------------------
    total_frames = 0
    frames_roi_found = 0

    frames_yolo_only = 0
    frames_gate_used = 0
    frames_sahi_used = 0

    hard_frames = 0
    hard_frames_saved = 0

    gate_zero_frames = 0
    sahi_recovered_frames = 0
    sahi_recovered_dets = 0

    # -------------------------
    # Loop
    # -------------------------
    frame_idx = -1
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        total_frames += 1

        band = auto_find_panorama_band(frame, args.row_energy_th, args.min_band_h, args.pad_y)
        if band is None:
            if not args.no_view:
                draw_text_with_background(
                    frame, "ROI not found (adjust --row-energy-th)", (10, 30),
                    text_color=TEXT_COLOR, bg_color=(0, 0, 200), font_scale=0.8, thickness=2
                )
                cv.imshow(window_name, frame)
                if cv.waitKey(1) & 0xFF == ord("q"):
                    break
            if writer is not None:
                writer.write(frame)
            continue

        frames_roi_found += 1
        y0, y1 = band
        roi = frame[y0:y1, :, :]
        roi_h, roi_w = roi.shape[:2]

        # ROI stats
        roi_gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
        roi_mean = float(roi_gray.mean())
        roi_std = float(roi_gray.std())

        roi_resized = preprocess_roi_to_training_domain(roi, args.target_w, args.target_h, args.force_grayscale)

        # Always run YOLO once (baseline + hardness)
        dets_gate = yolo_predict(yolo, roi_resized, device_str=args.device, conf=0.10, iou=0.50)
        gate_person_count, gate_max_conf, gate_min_h = det_stats_person(dets_gate, args.person_cls)

        # Mode handling
        dets_sahi = None
        if args.sahi == "off":
            dets_draw = dets_gate
            mode_used = "YOLO_ONLY"
            frames_yolo_only += 1

        elif args.sahi == "on":
            if sahi_model is None or get_sliced_prediction_fn is None:
                raise RuntimeError("SAHI is 'on' but SAHI model is not initialized.")
            dets_sahi = sahi_predict(
                roi_resized, sahi_model, get_sliced_prediction_fn,
                slice_h=args.slice_h, slice_w=args.slice_w,
                overlap_h=args.overlap_h, overlap_w=args.overlap_w
            )
            dets_draw = dets_sahi
            mode_used = "SAHI_ALWAYS"
            frames_sahi_used += 1

        else:  # gated
            if sahi_model is None or get_sliced_prediction_fn is None:
                raise RuntimeError("SAHI is 'gated' but SAHI model is not initialized.")

            use_sahi = not gate_says_skip_sahi(dets_gate, args.person_cls, args.gate_conf, args.gate_min_det)
            if use_sahi:
                dets_sahi = sahi_predict(
                    roi_resized, sahi_model, get_sliced_prediction_fn,
                    slice_h=args.slice_h, slice_w=args.slice_w,
                    overlap_h=args.overlap_h, overlap_w=args.overlap_w
                )
                dets_draw = dets_sahi
                mode_used = "SAHI"
                frames_sahi_used += 1
            else:
                dets_draw = dets_gate
                mode_used = "GATE"
                frames_gate_used += 1

        # SAHI recovery stats only when SAHI was actually executed
        if gate_person_count == 0:
            gate_zero_frames += 1
            if dets_sahi is not None:
                sahi_person_count_tmp, _, _ = det_stats_person(dets_sahi, args.person_cls)
                if sahi_person_count_tmp >= 1:
                    sahi_recovered_frames += 1
                    sahi_recovered_dets += int(sahi_person_count_tmp)

        # Hardness score (always based on gate + ROI)
        hard_score, is_hard, reasons = compute_hardness(
            gate_person_count=gate_person_count,
            gate_max_conf=gate_max_conf,
            gate_min_h_px=gate_min_h,
            roi_std=roi_std,
            hard_if_no_det=args.hard_no_det,
            hard_maxconf_lt=args.hard_maxconf_lt,
            hard_minh_lt_px=args.hard_minh_lt,
            hard_roi_std_lt=args.hard_roi_std_lt,
            hard_score_threshold=args.hard_score_th,
        )
        if is_hard:
            hard_frames += 1

        # FPS
        now = time.time()
        fps = 1.0 / (now - p_time) if frame_count > 0 else 0.0
        fps_sum += fps
        frame_count += 1
        avg_fps = fps_sum / frame_count
        p_time = now

        # Draw detections
        n_person_draw = draw_detections_on_frame(
            frame_bgr=frame,
            dets_roi_resized=dets_draw,
            roi_shape=(roi_h, roi_w),
            y0=y0, y1=y1,
            target_w=args.target_w,
            target_h=args.target_h,
            person_cls=args.person_cls,
            color=RANDOM_COLOR,
            text_color=TEXT_COLOR
        )

        # HUD
        draw_text_with_background(
            frame,
            f"Mode={args.sahi.upper()}  Used={mode_used}  Persons={n_person_draw}",
            (10, 30),
            text_color=TEXT_COLOR,
            bg_color=(50, 50, 50),
            font_scale=0.8,
            thickness=2
        )

        if args.sahi == "off":
            hud2 = f"FPS={fps:.2f} Avg={avg_fps:.2f}"
        else:
            hud2 = f"FPS={fps:.2f} Avg={avg_fps:.2f} | slice={args.slice_w} ov={args.overlap_w:.2f}"
        draw_text_with_background(
            frame,
            hud2,
            (10, 70),
            text_color=TEXT_COLOR,
            bg_color=(50, 50, 50),
            font_scale=0.7,
            thickness=2
        )

        draw_text_with_background(
            frame,
            f"Hard={int(is_hard)} score={hard_score} reasons={','.join(reasons) if reasons else 'none'}",
            (10, 110),
            text_color=TEXT_COLOR,
            bg_color=(50, 50, 50),
            font_scale=0.65,
            thickness=2
        )

        # SAHI stats for logging (if not used -> zeros)
        if dets_sahi is None:
            sahi_person_count = 0
            sahi_max_conf = 0.0
            sahi_min_h = float("inf")
        else:
            sahi_person_count, sahi_max_conf, sahi_min_h = det_stats_person(dets_sahi, args.person_cls)

        timestamp_sec = cap.get(cv.CAP_PROP_POS_MSEC) / 1000.0
        csv_w.writerow([
            frame_idx,
            f"{timestamp_sec:.3f}",
            y0, y1,
            mode_used,
            gate_person_count,
            f"{gate_max_conf:.4f}",
            f"{(gate_min_h if gate_min_h != float('inf') else -1):.2f}",
            sahi_person_count,
            f"{sahi_max_conf:.4f}",
            f"{(sahi_min_h if sahi_min_h != float('inf') else -1):.2f}",
            f"{roi_mean:.3f}",
            f"{roi_std:.3f}",
            hard_score,
            int(is_hard),
            ";".join(reasons),
            f"{fps:.3f}",
            f"{avg_fps:.3f}",
        ])

        # Save hard frames
        if args.save_hard_frames > 0 and is_hard and hard_frames_saved < args.save_hard_frames:
            out_img = hard_frames_dir / f"frame_{frame_idx:06d}_{mode_used}_score{hard_score}.png"
            cv.imwrite(str(out_img), frame)
            hard_frames_saved += 1

        # Output
        if writer is not None:
            writer.write(frame)

        if not args.no_view:
            cv.imshow(window_name, frame)
            if cv.waitKey(1) & 0xFF == ord("q"):
                break

    # Cleanup
    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_view:
        cv.destroyAllWindows()

    csv_f.close()

    # Summary
    roi_found_ratio = frames_roi_found / max(1, total_frames)
    hard_ratio = hard_frames / max(1, frames_roi_found)

    if args.sahi == "off":
        gate_used_ratio = 0.0
        sahi_used_ratio = 0.0
    elif args.sahi == "on":
        gate_used_ratio = 0.0
        sahi_used_ratio = frames_sahi_used / max(1, frames_roi_found)
    else:
        gate_used_ratio = frames_gate_used / max(1, frames_roi_found)
        sahi_used_ratio = frames_sahi_used / max(1, frames_roi_found)

    recover_ratio = sahi_recovered_frames / max(1, gate_zero_frames) if gate_zero_frames > 0 else 0.0

    summary_lines = [
        f"Video: {args.video}",
        f"Weights: {args.weights}",
        f"Device: {args.device}",
        f"SAHI mode: {args.sahi}",
        "",
        f"Total frames: {total_frames}",
        f"Frames with ROI found: {frames_roi_found} ({roi_found_ratio:.3f})",
        "",
        f"YOLO-only frames: {frames_yolo_only}",
        f"Gate-used frames: {frames_gate_used} ({gate_used_ratio:.3f})",
        f"SAHI-used frames: {frames_sahi_used} ({sahi_used_ratio:.3f})",
        "",
        f"Hard frames (by definition): {hard_frames} ({hard_ratio:.3f} of ROI-found frames)",
        "",
        f"Gate-zero frames: {gate_zero_frames}",
        f"SAHI recovered frames (gate=0, sahi>=1): {sahi_recovered_frames} ({recover_ratio:.3f} of gate-zero frames)",
        f"Total recovered person detections on recovered frames: {sahi_recovered_dets}",
        "",
        f"CSV log: {csv_path}",
        f"Summary: {summary_path}",
    ]
    if out_video is not None:
        summary_lines.append(f"Annotated video: {out_video}")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write("\n".join(summary_lines) + "\n")

    print(f"[OK] CSV written: {csv_path}")
    print(f"[OK] Summary written: {summary_path}")
    if args.save_hard_frames > 0:
        print(f"[OK] Saved hard frames: {hard_frames_saved} -> {hard_frames_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

