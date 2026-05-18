#!/usr/bin/env python3
"""
Run 3 videos simultaneously with their own YOLO weights and show predictions
in a single vertically stacked multi-panel canvas.

Expected example layout:
  videos/
    color.mp4
    output_gray.mp4
    signal.mp4

  weights/
    rgb.pt
    gray.pt
    signal.pt

Usage example:
python3 multi_video_multi_weight_subplot.py \
  --videos-dir /path/to/videos \
  --weights-dir /path/to/weights \
  --device cuda:0 \
  --imgsz 1024 \
  --conf 0.20 \
  --panel-w 1700 \
  --panel-h 300 \
  --save-video \
  --output vertical_ieee_predictions.mp4
"""

from ultralytics import YOLO
import cv2 as cv
import torch
import time
import argparse
import numpy as np
from pathlib import Path


# -------------------------
# Drawing helpers
# -------------------------
def draw_text_with_background(
    image,
    text,
    position,
    font=cv.FONT_HERSHEY_SIMPLEX,
    font_scale=0.6,
    text_color=(255, 255, 255),
    bg_color=(0, 0, 0),
    thickness=1,
    alpha=0.65,
    pad_x=6,
    pad_y=5,
):
    text_size, baseline = cv.getTextSize(text, font, font_scale, thickness)
    tw, th = text_size
    x, y = position

    x1 = x
    y1 = y - th - pad_y
    x2 = x + tw + 2 * pad_x
    y2 = y + baseline + pad_y

    overlay = image.copy()
    cv.rectangle(overlay, (x1, y1), (x2, y2), bg_color, -1)
    cv.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    cv.putText(
        image,
        text,
        (x + pad_x, y),
        font,
        font_scale,
        text_color,
        thickness,
        cv.LINE_AA,
    )


def letterbox_resize(img, target_w, target_h, color=(245, 245, 245)):
    h, w = img.shape[:2]
    if h == 0 or w == 0:
        return np.full((target_h, target_w, 3), color, dtype=np.uint8)

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))

    interp = cv.INTER_AREA if scale < 1.0 else cv.INTER_LINEAR
    resized = cv.resize(img, (new_w, new_h), interpolation=interp)

    canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)
    x0 = (target_w - new_w) // 2
    y0 = (target_h - new_h) // 2
    canvas[y0:y0 + new_h, x0:x0 + new_w] = resized
    return canvas


def ensure_bgr(frame):
    if frame is None:
        return None
    if len(frame.shape) == 2:
        return cv.cvtColor(frame, cv.COLOR_GRAY2BGR)
    if frame.shape[2] == 1:
        return cv.cvtColor(frame, cv.COLOR_GRAY2BGR)
    return frame


# -------------------------
# Panel inference wrapper
# -------------------------
class VideoPanel:
    def __init__(self, name, video_path, weight_path, device="cuda:0", conf=0.20, imgsz=1024):
        self.name = name
        self.video_path = str(video_path)
        self.weight_path = str(weight_path)
        self.device = device
        self.conf = conf
        self.imgsz = imgsz

        self.model = YOLO(self.weight_path)
        self.cap = cv.VideoCapture(self.video_path)

        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")

        self.fps_in = self.cap.get(cv.CAP_PROP_FPS)
        if self.fps_in <= 0:
            self.fps_in = 25.0

        self.width = int(self.cap.get(cv.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        self.frame_count = int(self.cap.get(cv.CAP_PROP_FRAME_COUNT))

        self.frame_idx = 0
        self.total_infer_time = 0.0
        self.total_frames_done = 0

    def read_and_predict(self):
        ret, frame = self.cap.read()
        if not ret:
            return False, None

        frame = ensure_bgr(frame)
        original = frame.copy()

        t0 = time.time()
        results = self.model.predict(
            source=frame,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            stream=False,
        )
        infer_time = time.time() - t0

        self.total_infer_time += infer_time
        self.total_frames_done += 1

        annotated = original.copy()
        person_count = 0
        det_count = 0
        best_conf = 0.0

        for r in results:
            if r.boxes is None:
                continue

            names = r.names if hasattr(r, "names") else self.model.names

            for b in r.boxes:
                det_count += 1

                cls_id = int(b.cls[0])
                conf = float(b.conf[0])
                x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())

                cls_name = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                label = f"{cls_name} {conf:.2f}"

                if cls_name.lower() == "person" or cls_id == 0:
                    person_count += 1

                best_conf = max(best_conf, conf)

                color = (40, 160, 40)
                cv.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                draw_text_with_background(
                    annotated,
                    label,
                    (x1, max(20, y1 - 6)),
                    text_color=(255, 255, 255),
                    bg_color=color,
                    font_scale=0.55,
                    thickness=1,
                    alpha=0.78,
                )

        avg_fps = 0.0
        if self.total_infer_time > 0:
            avg_fps = self.total_frames_done / self.total_infer_time

        self.frame_idx += 1

        info = {
            "frame_idx": self.frame_idx,
            "det_count": det_count,
            "person_count": person_count,
            "best_conf": best_conf,
            "avg_fps": avg_fps,
        }

        return True, (annotated, info)

    def release(self):
        if self.cap is not None:
            self.cap.release()


# -------------------------
# Vertical IEEE-style layout
# -------------------------
def draw_header_strip(canvas, x0, y0, panel_w, header_h, title, info):
    # Dark header bar
    cv.rectangle(canvas, (x0, y0), (x0 + panel_w, y0 + header_h), (38, 38, 38), -1)

    # Divider line
    cv.line(canvas, (x0, y0 + header_h - 1), (x0 + panel_w, y0 + header_h - 1), (120, 120, 120), 1)

    draw_text_with_background(
        canvas,
        title,
        (x0 + 12, y0 + 28),
        text_color=(255, 255, 255),
        bg_color=(70, 70, 70),
        font_scale=0.78,
        thickness=2,
        alpha=0.88,
    )

    line2 = f"Frame={info['frame_idx']}   Detections={info['det_count']}   Person={info['person_count']}"
    line3 = f"BestConf={info['best_conf']:.2f}   AvgFPS={info['avg_fps']:.2f}"

    draw_text_with_background(
        canvas,
        line2,
        (x0 + 150, y0 + 22),
        text_color=(255, 255, 255),
        bg_color=(55, 55, 55),
        font_scale=0.54,
        thickness=1,
        alpha=0.84,
    )
    draw_text_with_background(
        canvas,
        line3,
        (x0 + 150, y0 + 43),
        text_color=(255, 255, 255),
        bg_color=(55, 55, 55),
        font_scale=0.54,
        thickness=1,
        alpha=0.84,
    )


def build_three_panel_canvas(
    rgb_img,
    gray_img,
    signal_img,
    info_rgb,
    info_gray,
    info_signal,
    panel_w=960,
    panel_h=260,
    header_h=52,
    margin=12,
    footer_h=40,
):
    rgb_panel = letterbox_resize(rgb_img, panel_w, panel_h)
    gray_panel = letterbox_resize(gray_img, panel_w, panel_h)
    signal_panel = letterbox_resize(signal_img, panel_w, panel_h)

    titles = ["RGB", "GRAY", "SIGNAL"]
    infos = [info_rgb, info_gray, info_signal]
    panels = [rgb_panel, gray_panel, signal_panel]

    block_h = header_h + panel_h
    canvas_w = panel_w + 2 * margin
    canvas_h = margin + 3 * block_h + 2 * margin + footer_h
    canvas = np.full((canvas_h, canvas_w, 3), 250, dtype=np.uint8)

    for i, (title, panel, info) in enumerate(zip(titles, panels, infos)):
        x0 = margin
        y0 = margin + i * block_h

        # outer border for full block
        cv.rectangle(
            canvas,
            (x0, y0),
            (x0 + panel_w, y0 + block_h),
            (145, 145, 145),
            1,
        )

        draw_header_strip(canvas, x0, y0, panel_w, header_h, title, info)

        img_y0 = y0 + header_h
        canvas[img_y0:img_y0 + panel_h, x0:x0 + panel_w] = panel

        # thin border around image area
        cv.rectangle(
            canvas,
            (x0, img_y0),
            (x0 + panel_w, img_y0 + panel_h),
            (160, 160, 160),
            1,
        )

    return canvas


# -------------------------
# CLI
# -------------------------
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos-dir", required=True, help="Folder containing color.mp4, output_gray.mp4, signal.mp4")
    ap.add_argument("--weights-dir", required=True, help="Folder containing rgb.pt, gray.pt, signal.pt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--panel-w", type=int, default=1000)
    ap.add_argument("--panel-h", type=int, default=280)
    ap.add_argument("--save-video", action="store_true")
    ap.add_argument("--output", default="vertical_ieee_predictions.mp4")
    ap.add_argument("--no-view", action="store_true")
    return ap.parse_args()


# -------------------------
# Main
# -------------------------
def main():
    args = parse_args()

    if args.device.startswith("cuda"):
        try:
            torch.cuda.set_device(int(args.device.split(":")[-1]))
        except Exception:
            pass

    videos_dir = Path(args.videos_dir)
    weights_dir = Path(args.weights_dir)

    rgb_video = videos_dir / "color.mp4"
    gray_video = videos_dir / "output_gray.mp4"
    signal_video = videos_dir / "signal.mp4"

    rgb_weight = weights_dir / "rgb.pt"
    gray_weight = weights_dir / "gray.pt"
    signal_weight = weights_dir / "signal.pt"

    required_paths = [
        rgb_video, gray_video, signal_video,
        rgb_weight, gray_weight, signal_weight,
    ]
    for p in required_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    rgb_panel = VideoPanel("RGB", rgb_video, rgb_weight, device=args.device, conf=args.conf, imgsz=args.imgsz)
    gray_panel = VideoPanel("GRAY", gray_video, gray_weight, device=args.device, conf=args.conf, imgsz=args.imgsz)
    signal_panel = VideoPanel("SIGNAL", signal_video, signal_weight, device=args.device, conf=args.conf, imgsz=args.imgsz)

    writer = None
    window_name = "Vertical Multi-Video Multi-Weight YOLO Prediction"

    if not args.no_view:
        cv.namedWindow(window_name, cv.WINDOW_NORMAL)

    total_t0 = time.time()
    global_frame = 0

    try:
        while True:
            ok1, out1 = rgb_panel.read_and_predict()
            ok2, out2 = gray_panel.read_and_predict()
            ok3, out3 = signal_panel.read_and_predict()

            if not (ok1 and ok2 and ok3):
                break

            rgb_img, info1 = out1
            gray_img, info2 = out2
            signal_img, info3 = out3

            canvas = build_three_panel_canvas(
                rgb_img, gray_img, signal_img,
                info1, info2, info3,
                panel_w=args.panel_w,
                panel_h=args.panel_h,
            )

            elapsed = time.time() - total_t0
            global_frame += 1
            global_fps = global_frame / elapsed if elapsed > 0 else 0.0

            draw_text_with_background(
                canvas,
                f"Global Frame={global_frame}   WallFPS={global_fps:.2f}",
                (12, canvas.shape[0] - 12),
                text_color=(255, 255, 255),
                bg_color=(80, 80, 80),
                font_scale=0.62,
                thickness=2,
                alpha=0.86,
            )

            if writer is None and args.save_video:
                h, w = canvas.shape[:2]
                fourcc = cv.VideoWriter_fourcc(*"mp4v")
                out_fps = min(rgb_panel.fps_in, gray_panel.fps_in, signal_panel.fps_in)
                if out_fps <= 0:
                    out_fps = 20.0
                writer = cv.VideoWriter(args.output, fourcc, out_fps, (w, h))
                if not writer.isOpened():
                    raise RuntimeError(f"Could not open output video: {args.output}")

            if writer is not None:
                writer.write(canvas)

            if not args.no_view:
                cv.imshow(window_name, canvas)
                key = cv.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

    finally:
        rgb_panel.release()
        gray_panel.release()
        signal_panel.release()

        if writer is not None:
            writer.release()

        if not args.no_view:
            cv.destroyAllWindows()

    print("[OK] Finished multi-video prediction.")
    if args.save_video:
        print(f"[OK] Saved combined video: {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
