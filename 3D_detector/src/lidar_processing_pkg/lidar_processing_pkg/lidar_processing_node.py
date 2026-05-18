#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from sensor_msgs.msg import Image, PointCloud2
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import Point
from builtin_interfaces.msg import Duration

from cv_bridge import CvBridge
import cv2
import numpy as np
import struct
import time

from ultralytics import YOLO
from message_filters import Subscriber, ApproximateTimeSynchronizer


class LidarProcessingNode(Node):
    def __init__(self):
        super().__init__('lidar_processing_node')

        # -------------------------
        # Parameters (debug-safe defaults)
        # -------------------------
        self.declare_parameter('image_topic', '/ouster/signal_image')
        self.declare_parameter('cloud_topic', '/ouster/points')
        self.declare_parameter('model_path', 'best.pt')
        self.declare_parameter('class_id', 0)

        self.declare_parameter('sync_slop', 0.20)
        self.declare_parameter('sync_queue', 80)
        self.declare_parameter('max_stamp_dt', 0.12)
        self.declare_parameter('require_new_cloud', False)

        self.declare_parameter('bbox_stride', 2)
        self.declare_parameter('min_points', 30)

        self.declare_parameter('range_gate_percentile', 12.0)
        self.declare_parameter('range_gate_margin', 0.35)

        self.declare_parameter('use_z_gate', True)
        self.declare_parameter('z_min', -1.2)
        self.declare_parameter('z_max',  2.5)

        self.declare_parameter('seam_wide_box_ratio', 0.55)
        self.declare_parameter('seam_margin_px', 20)

        self.declare_parameter('yolo_imgsz_h', 128)
        self.declare_parameter('yolo_imgsz_w', 1024)

        self.declare_parameter('enable_3d_filter', True)
        self.declare_parameter('ema_alpha', 0.30)
        self.declare_parameter('max_jump_m', 1.2)
        self.declare_parameter('track_timeout_sec', 1.0)

        self.declare_parameter('adaptive_box', True)
        self.declare_parameter('box_q_low', 5.0)
        self.declare_parameter('box_q_high', 95.0)

        self.declare_parameter('min_box_x', 0.20)
        self.declare_parameter('min_box_y', 0.20)
        self.declare_parameter('min_box_z', 0.50)
        self.declare_parameter('max_box_x', 1.20)
        self.declare_parameter('max_box_y', 1.20)
        self.declare_parameter('max_box_z', 2.20)

        self.declare_parameter('fallback_box_x', 0.30)
        self.declare_parameter('fallback_box_y', 0.30)
        self.declare_parameter('fallback_box_z', 0.60)

        self.declare_parameter('marker_lifetime_sec', 1.0)
        self.declare_parameter('line_width', 0.02)

        # -------------------------
        # Load params
        # -------------------------
        self.image_topic = self.get_parameter('image_topic').value
        self.cloud_topic = self.get_parameter('cloud_topic').value
        self.model_path = self.get_parameter('model_path').value
        self.class_id = int(self.get_parameter('class_id').value)

        self.sync_slop = float(self.get_parameter('sync_slop').value)
        self.sync_queue = int(self.get_parameter('sync_queue').value)
        self.max_stamp_dt = float(self.get_parameter('max_stamp_dt').value)
        self.require_new_cloud = bool(self.get_parameter('require_new_cloud').value)

        self.bbox_stride = int(self.get_parameter('bbox_stride').value)
        self.min_points = int(self.get_parameter('min_points').value)

        self.range_gate_percentile = float(self.get_parameter('range_gate_percentile').value)
        self.range_gate_margin = float(self.get_parameter('range_gate_margin').value)

        self.use_z_gate = bool(self.get_parameter('use_z_gate').value)
        self.z_min = float(self.get_parameter('z_min').value)
        self.z_max = float(self.get_parameter('z_max').value)

        self.seam_wide_box_ratio = float(self.get_parameter('seam_wide_box_ratio').value)
        self.seam_margin_px = int(self.get_parameter('seam_margin_px').value)

        self.yolo_imgsz_h = int(self.get_parameter('yolo_imgsz_h').value)
        self.yolo_imgsz_w = int(self.get_parameter('yolo_imgsz_w').value)

        self.enable_3d_filter = bool(self.get_parameter('enable_3d_filter').value)
        self.ema_alpha = float(self.get_parameter('ema_alpha').value)
        self.max_jump_m = float(self.get_parameter('max_jump_m').value)
        self.track_timeout_sec = float(self.get_parameter('track_timeout_sec').value)

        self.adaptive_box = bool(self.get_parameter('adaptive_box').value)
        self.box_q_low = float(self.get_parameter('box_q_low').value)
        self.box_q_high = float(self.get_parameter('box_q_high').value)

        self.min_box_x = float(self.get_parameter('min_box_x').value)
        self.min_box_y = float(self.get_parameter('min_box_y').value)
        self.min_box_z = float(self.get_parameter('min_box_z').value)
        self.max_box_x = float(self.get_parameter('max_box_x').value)
        self.max_box_y = float(self.get_parameter('max_box_y').value)
        self.max_box_z = float(self.get_parameter('max_box_z').value)

        self.fallback_box_x = float(self.get_parameter('fallback_box_x').value)
        self.fallback_box_y = float(self.get_parameter('fallback_box_y').value)
        self.fallback_box_z = float(self.get_parameter('fallback_box_z').value)

        lt = float(self.get_parameter('marker_lifetime_sec').value)
        self.marker_lifetime = Duration(sec=int(lt), nanosec=int((lt - int(lt)) * 1e9))
        self.line_width = float(self.get_parameter('line_width').value)

        # -------------------------
        # QoS
        # -------------------------
        qos_best_effort = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            durability=DurabilityPolicy.VOLATILE
        )

        # -------------------------
        # State
        # -------------------------
        self.bridge = CvBridge()
        self.current_marker_ids = set()

        self.last_cloud_stamp_ns = None
        self.drop_counter = 0
        self.keep_counter = 0
        self.cb_counter = 0

        self.track_state = {}  # track_id -> {'center': np.array(3), 'stamp_ns': int}

        # -------------------------
        # YOLO
        # -------------------------
        self.get_logger().info(f"Loading YOLO model: {self.model_path}")
        self.model = YOLO(self.model_path)
        self.model.overrides = {'classes': [self.class_id]}
        self.get_logger().info("YOLO loaded.")

        # -------------------------
        # Publishers
        # -------------------------
        self.tracked_objects_pub = self.create_publisher(String, '/camera/tracked_objects', 10)
        self.bbox_pub = self.create_publisher(MarkerArray, '/ouster/bounding_boxes_3d', 10)
        self.annotated_image_pub = self.create_publisher(Image, '/camera/annotated_image', 10)

        # -------------------------
        # Synced subscribers
        # -------------------------
        self.img_sub = Subscriber(self, Image, self.image_topic, qos_profile=qos_best_effort)
        self.pc_sub = Subscriber(self, PointCloud2, self.cloud_topic, qos_profile=qos_best_effort)

        self.sync = ApproximateTimeSynchronizer(
            [self.img_sub, self.pc_sub],
            queue_size=self.sync_queue,
            slop=self.sync_slop
        )
        self.sync.registerCallback(self.synced_callback)

        self.get_logger().info(f"Subscribed:\n  image: {self.image_topic}\n  cloud: {self.cloud_topic}")
        self.get_logger().info(f"Sync: slop={self.sync_slop}s queue={self.sync_queue} max_stamp_dt={self.max_stamp_dt}s require_new_cloud={self.require_new_cloud}")
        self.get_logger().info("Node ready.")

    @staticmethod
    def _stamp_to_ns(stamp):
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)

    def _log_stats(self, extra=""):
        if (self.cb_counter % 30) == 0:
            total = self.drop_counter + self.keep_counter
            keep_ratio = (self.keep_counter / total) if total > 0 else 0.0
            self.get_logger().info(
                f"cb={self.cb_counter} keep={self.keep_counter} drop={self.drop_counter} keep_ratio={keep_ratio:.2f} {extra}".strip()
            )

    def _cleanup_tracks(self, now_ns: int):
        timeout_ns = int(self.track_timeout_sec * 1e9)
        stale = [tid for tid, st in self.track_state.items() if (now_ns - st['stamp_ns']) > timeout_ns]
        for tid in stale:
            del self.track_state[tid]

    def synced_callback(self, img_msg: Image, pc_msg: PointCloud2):
        self.cb_counter += 1

        # Hard timestamp gate
        t_img = self._stamp_to_ns(img_msg.header.stamp)
        t_pc = self._stamp_to_ns(pc_msg.header.stamp)
        dt = abs(t_img - t_pc) / 1e9

        if dt > self.max_stamp_dt:
            self.drop_counter += 1
            self._log_stats(extra=f"(drop dt={dt:.3f}s)")
            return

        if self.require_new_cloud:
            if self.last_cloud_stamp_ns is not None and t_pc == self.last_cloud_stamp_ns:
                self.drop_counter += 1
                self._log_stats(extra="(drop reused cloud)")
                return
            self.last_cloud_stamp_ns = t_pc

        if pc_msg.height <= 1 or pc_msg.width <= 1:
            self.drop_counter += 1
            self._log_stats(extra="(drop unorganized cloud)")
            return

        if img_msg.height != pc_msg.height or img_msg.width != pc_msg.width:
            self.drop_counter += 1
            self._log_stats(extra="(drop dims mismatch)")
            return

        x_off, y_off, z_off = self._get_xyz_offsets(pc_msg)
        if x_off is None:
            self.drop_counter += 1
            self._log_stats(extra="(drop missing xyz)")
            return

        # Convert image
        cv_image = self.bridge.imgmsg_to_cv2(img_msg, desired_encoding='passthrough')
        if cv_image is None or cv_image.size == 0:
            self.drop_counter += 1
            self._log_stats(extra="(drop empty image)")
            return

        max_val = float(np.max(cv_image))
        if max_val <= 1e-6:
            self.drop_counter += 1
            self._log_stats(extra="(drop low dynamic range)")
            return

        cv_8u = cv2.convertScaleAbs(cv_image, alpha=(255.0 / max_val))
        cv_bgr = cv2.cvtColor(cv_8u, cv2.COLOR_GRAY2BGR)

        # YOLO
        results = self.model.track(
            cv_bgr,
            persist=True,
            imgsz=(self.yolo_imgsz_h, self.yolo_imgsz_w),
            verbose=False
        )

        # Always publish annotated image
        annotated = self.draw_bounding_boxes(cv_bgr.copy(), results)
        self.annotated_image_pub.publish(self.bridge.cv2_to_imgmsg(annotated, encoding="bgr8"))

        # Dets
        dets = self.results_to_dets(results)
        self.publish_tracked_objects(dets)

        # 3D projection
        if dets.shape[0] > 0:
            self.project_bboxes_to_3d(dets, pc_msg, x_off, y_off, z_off)

        self._cleanup_tracks(t_pc)
        self.keep_counter += 1
        self._log_stats(extra=f"(keep dt={dt:.3f}s dets={dets.shape[0]})")

    def results_to_dets(self, results):
        dets = []
        if not results or results[0].boxes is None:
            return np.empty((0, 6), dtype=np.float32)
        for box in results[0].boxes:
            if box.id is None:
                continue
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
            conf = float(box.conf[0])
            obj_id = int(box.id[0])
            dets.append([x1, y1, x2, y2, conf, obj_id])
        if len(dets) == 0:
            return np.empty((0, 6), dtype=np.float32)
        return np.array(dets, dtype=np.float32)

    def publish_tracked_objects(self, dets: np.ndarray):
        msg = String()
        if dets.shape[0] == 0:
            msg.data = ""
        else:
            msg.data = "\n".join(
                [f"ID:{int(d[5])} BBox:[{int(d[0])},{int(d[1])},{int(d[2])},{int(d[3])}] Conf:{d[4]:.2f}" for d in dets]
            )
        self.tracked_objects_pub.publish(msg)

    def draw_bounding_boxes(self, image, results):
        class_names = self.model.names
        if not results or results[0].boxes is None:
            return image
        for box in results[0].boxes:
            if box.id is None:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            class_id = int(box.cls[0])
            class_name = class_names.get(class_id, str(class_id))
            track_id = int(box.id[0])

            box_color = (0, 140, 255)
            thickness = 1
            font_scale = 0.4
            font_thickness = 1

            cv2.rectangle(image, (x1, y1), (x2, y2), box_color, thickness)
            label = f"{class_name} {track_id}"
            (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            y_top = max(0, y1 - th - base)
            cv2.rectangle(image, (x1, y_top), (x1 + tw, y1), box_color, -1)
            cv2.putText(image, label, (x1, y1 - base),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255),
                        font_thickness, lineType=cv2.LINE_AA)
        return image

    def project_bboxes_to_3d(self, dets, pc_msg: PointCloud2, x_off, y_off, z_off):
        H = int(pc_msg.height)
        W = int(pc_msg.width)
        pc_stamp_ns = self._stamp_to_ns(pc_msg.header.stamp)

        marker_array = MarkerArray()
        new_ids = set()

        for det in dets:
            x1, y1, x2, y2, _, obj_id = det
            tid = int(obj_id)

            x1 = int(np.clip(x1, 0, W - 1))
            x2 = int(np.clip(x2, 0, W - 1))
            y1 = int(np.clip(y1, 0, H - 1))
            y2 = int(np.clip(y2, 0, H - 1))
            if x2 <= x1 or y2 <= y1:
                continue

            roi_w = x2 - x1
            seam_candidate = (roi_w > int(W * self.seam_wide_box_ratio)) or (x1 <= self.seam_margin_px) or (x2 >= (W - 1 - self.seam_margin_px))

            if seam_candidate:
                xyz = self._extract_xyz_seam_aware(pc_msg, x1, y1, x2, y2, x_off, y_off, z_off)
            else:
                xyz = self._roi_xyz(pc_msg, x1, y1, x2, y2, x_off, y_off, z_off)

            xyz = self._foreground_filter_xyz(xyz)
            if xyz.shape[0] < self.min_points:
                continue

            center_raw = np.median(xyz, axis=0)
            center = self._filter_center(tid, center_raw, pc_stamp_ns) if self.enable_3d_filter else center_raw

            sx, sy, sz = self._adaptive_size_from_xyz(xyz) if self.adaptive_box else (self.fallback_box_x, self.fallback_box_y, self.fallback_box_z)

            corners = self._bbox_corners(center, sx, sy, sz)

            wire_id = tid
            fill_id = tid + 50000
            text_id = tid + 100000

            # Wireframe (use pc header stamp)
            line = Marker()
            line.header = pc_msg.header
            line.type = Marker.LINE_LIST
            line.action = Marker.ADD
            line.scale.x = self.line_width
            line.color.a = 1.0
            line.color.r = 1.0
            line.color.g = 1.0
            line.color.b = 0.0
            line.id = wire_id
            line.lifetime = self.marker_lifetime

            edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
            for a, b in edges:
                line.points.append(Point(x=float(corners[a,0]), y=float(corners[a,1]), z=float(corners[a,2])))
                line.points.append(Point(x=float(corners[b,0]), y=float(corners[b,1]), z=float(corners[b,2])))

            marker_array.markers.append(line)
            new_ids.add(wire_id)

            # Fill
            fill = Marker()
            fill.header = pc_msg.header
            fill.type = Marker.CUBE
            fill.action = Marker.ADD
            fill.scale.x = float(sx)
            fill.scale.y = float(sy)
            fill.scale.z = float(sz)
            fill.color.a = 0.25
            fill.color.r = 1.0
            fill.color.g = 1.0
            fill.color.b = 0.0
            fill.pose.position.x = float(center[0])
            fill.pose.position.y = float(center[1])
            fill.pose.position.z = float(center[2])
            fill.id = fill_id
            fill.lifetime = self.marker_lifetime

            marker_array.markers.append(fill)
            new_ids.add(fill_id)

            # Text
            txt = Marker()
            txt.header = pc_msg.header
            txt.type = Marker.TEXT_VIEW_FACING
            txt.action = Marker.ADD
            txt.pose.position.x = float(center[0])
            txt.pose.position.y = float(center[1])
            txt.pose.position.z = float(center[2] + 0.6)
            txt.scale.z = 0.12
            txt.color.a = 1.0
            txt.color.r = 1.0
            txt.color.g = 1.0
            txt.color.b = 0.0
            txt.text = f"{tid}"
            txt.id = text_id
            txt.lifetime = self.marker_lifetime

            marker_array.markers.append(txt)
            new_ids.add(text_id)

        # delete stale
        for mid in (self.current_marker_ids - new_ids):
            m = Marker()
            m.header = pc_msg.header
            m.action = Marker.DELETE
            m.id = int(mid)
            marker_array.markers.append(m)

        self.current_marker_ids = new_ids

        if marker_array.markers:
            self.bbox_pub.publish(marker_array)

    def _roi_xyz(self, pc_msg, x1, y1, x2, y2, x_off, y_off, z_off):
        data = pc_msg.data
        ps = pc_msg.point_step
        rs = pc_msg.row_step
        xyz = []
        for v in range(y1, y2, self.bbox_stride):
            rb = v * rs
            for u in range(x1, x2, self.bbox_stride):
                base = rb + u * ps
                try:
                    x = struct.unpack_from('f', data, base + x_off)[0]
                    y = struct.unpack_from('f', data, base + y_off)[0]
                    z = struct.unpack_from('f', data, base + z_off)[0]
                except struct.error:
                    continue
                if np.isfinite(x) and np.isfinite(y) and np.isfinite(z):
                    xyz.append([x, y, z])
        return np.array(xyz, dtype=np.float32) if xyz else np.empty((0,3), dtype=np.float32)

    def _extract_xyz_seam_aware(self, pc_msg, x1, y1, x2, y2, x_off, y_off, z_off):
        W = int(pc_msg.width)
        candidates = []
        roi_w = x2 - x1

        if roi_w > int(W * self.seam_wide_box_ratio):
            mid = (x1 + x2) // 2
            if mid > x1:
                candidates.append((x1, y1, mid, y2))
            if x2 > mid:
                candidates.append((mid, y1, x2, y2))
        else:
            candidates.append((x1, y1, x2, y2))

        if x1 <= self.seam_margin_px:
            candidates.append((0, y1, x2, y2))
        if x2 >= (W - 1 - self.seam_margin_px):
            candidates.append((x1, y1, W - 1, y2))

        best = np.empty((0, 3), dtype=np.float32)
        best_score = -1.0
        for (cx1, cy1, cx2, cy2) in candidates:
            xyz = self._roi_xyz(pc_msg, cx1, cy1, cx2, cy2, x_off, y_off, z_off)
            xyz = self._foreground_filter_xyz(xyz)
            if xyz.shape[0] == 0:
                continue
            r = np.linalg.norm(xyz, axis=1)
            score = float(xyz.shape[0]) / (float(np.median(r)) + 1e-3)
            if score > best_score:
                best_score = score
                best = xyz
        return best

    def _foreground_filter_xyz(self, xyz):
        if xyz is None or xyz.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float32)

        if self.use_z_gate:
            z = xyz[:, 2]
            xyz = xyz[(z >= self.z_min) & (z <= self.z_max)]
            if xyz.shape[0] == 0:
                return np.empty((0, 3), dtype=np.float32)

        r = np.linalg.norm(xyz, axis=1)
        p = float(np.percentile(r, self.range_gate_percentile))
        xyz = xyz[r <= (p + self.range_gate_margin)]
        return xyz if xyz.shape[0] else np.empty((0, 3), dtype=np.float32)

    def _filter_center(self, track_id, center_raw, stamp_ns):
        st = self.track_state.get(track_id, None)
        if st is None:
            self.track_state[track_id] = {'center': center_raw.astype(np.float32), 'stamp_ns': int(stamp_ns)}
            return center_raw
        prev = st['center']
        if float(np.linalg.norm(center_raw - prev)) > self.max_jump_m:
            st['stamp_ns'] = int(stamp_ns)
            return prev
        a = float(self.ema_alpha)
        filt = (1.0 - a) * prev + a * center_raw
        st['center'] = filt.astype(np.float32)
        st['stamp_ns'] = int(stamp_ns)
        return filt

    def _adaptive_size_from_xyz(self, xyz):
        if xyz.shape[0] < self.min_points:
            return self.fallback_box_x, self.fallback_box_y, self.fallback_box_z

        lo = np.percentile(xyz, self.box_q_low, axis=0)
        hi = np.percentile(xyz, self.box_q_high, axis=0)
        sx, sy, sz = (hi - lo).tolist()

        sx = float(np.clip(max(1e-3, sx), self.min_box_x, self.max_box_x))
        sy = float(np.clip(max(1e-3, sy), self.min_box_y, self.max_box_y))
        sz = float(np.clip(max(1e-3, sz), self.min_box_z, self.max_box_z))
        return sx, sy, sz

    def _bbox_corners(self, c, sx, sy, sz):
        cx, cy, cz = float(c[0]), float(c[1]), float(c[2])
        hx, hy, hz = sx / 2.0, sy / 2.0, sz / 2.0
        return np.array([
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ], dtype=np.float32)

    def _get_xyz_offsets(self, pc_msg):
        x_off = y_off = z_off = None
        for f in pc_msg.fields:
            if f.name == 'x':
                x_off = f.offset
            elif f.name == 'y':
                y_off = f.offset
            elif f.name == 'z':
                z_off = f.offset
        if x_off is None or y_off is None or z_off is None:
            return None, None, None
        return x_off, y_off, z_off


def main(args=None):
    rclpy.init(args=args)
    node = LidarProcessingNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()

