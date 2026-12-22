"""YOLO (.pt and .onnx) object detection, class inspection, and ByteTrack tracking.

Supports:
- Ultralytics ``.pt`` weights via ``ultralytics.YOLO``
- ONNX ``.onnx`` weights via ``onnxruntime.InferenceSession`` (FP32 & FP16, static or dynamic shapes)
- Automatic ``model.names`` inspection (including built-in class labels for ``Weser87/yolov8_aimbot`` ``sunxds`` models when ONNX metadata is stripped)
- Camera-motion-compensated two-stage ByteTrack multi-object tracking so ``track_id`` stays persistent even across high-speed mouse flicks.
"""

from __future__ import annotations

import ast
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.config import ClassMapping

logger = logging.getLogger(__name__)

# Known class layout for Weser87/yolov8_aimbot (sunxds models) when ONNX metadata lacks names
SUNXDS_CLASS_NAMES: dict[int, str] = {
    0: "player",
    1: "bot",
    2: "weapon",
    3: "outline",
    4: "dead_body",
    5: "hideout_target_human",
    6: "hideout_target_balls",
    7: "head",
    8: "smoke",
    9: "fire",
}


@dataclass
class DetectedBox:
    """Single tracked detection within a video frame."""

    track_id: int
    class_id: int
    class_name: str
    conf: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) in video pixels
    center: tuple[float, float]  # (cx, cy) in video pixels

    @property
    def width(self) -> float:
        return max(1.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(1.0, self.bbox[3] - self.bbox[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "track_id": int(self.track_id),
            "class_id": int(self.class_id),
            "class_name": self.class_name,
            "conf": round(float(self.conf), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "center": [round(float(v), 2) for v in self.center],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectedBox:
        bbox = tuple(float(v) for v in data["bbox"])
        center = tuple(float(v) for v in data["center"])
        return cls(
            track_id=int(data["track_id"]),
            class_id=int(data["class_id"]),
            class_name=str(data.get("class_name", str(data["class_id"]))),
            conf=float(data["conf"]),
            bbox=(bbox[0], bbox[1], bbox[2], bbox[3]),
            center=(center[0], center[1]),
        )


@dataclass
class RawFrameInference:
    """Cached per-frame inference output prior to heuristic scoring."""

    frame_idx: int
    timestamp: float
    boxes: list[DetectedBox] = field(default_factory=list)
    camera_delta: tuple[float, float] = (0.0, 0.0)  # (cam_dx, cam_dy) background shift in px
    is_duplicate: bool = False  # True when OBS/YouTube/Twitch repeated an identical encoder frame

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "frame_idx": int(self.frame_idx),
            "timestamp": round(float(self.timestamp), 6),
            "boxes": [b.to_dict() for b in self.boxes],
            "camera_delta": [round(float(self.camera_delta[0]), 3), round(float(self.camera_delta[1]), 3)],
        }
        if self.is_duplicate:
            payload["is_duplicate"] = True
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RawFrameInference:
        cam = data.get("camera_delta", [0.0, 0.0])
        return cls(
            frame_idx=int(data["frame_idx"]),
            timestamp=float(data["timestamp"]),
            boxes=[DetectedBox.from_dict(b) for b in data.get("boxes", [])],
            camera_delta=(float(cam[0]), float(cam[1])),
            is_duplicate=bool(data.get("is_duplicate", False)),
        )


def _parse_names_metadata(raw_names: Any) -> dict[int, str]:
    """Parse Ultralytics or ONNX custom metadata ``names`` into ``{int: str}``."""
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in raw_names.items()}
    if isinstance(raw_names, (list, tuple)):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, str) and raw_names.strip():
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(raw_names)
                if isinstance(parsed, dict):
                    return {int(k): str(v) for k, v in parsed.items()}
                if isinstance(parsed, (list, tuple)):
                    return {idx: str(name) for idx, name in enumerate(parsed)}
            except Exception:
                continue
    return {}


def _infer_num_classes_from_onnx_output(output_shape: list[Any]) -> int:
    """Infer class count from YOLOv8 ONNX output tensor dimensions."""
    numeric_dims = [int(d) for d in output_shape if isinstance(d, int) and d > 0]
    if len(numeric_dims) >= 2:
        # Typical YOLOv8: [1, 4 + nc, 8400] or [1, 8400, 4 + nc]
        candidates = [d for d in numeric_dims[1:] if 4 < d <= 1000]
        if candidates:
            return min(candidates) - 4
    return 0


def inspect_model_classes(model_path: str | Path) -> dict[int, str]:
    """Inspect ``model.names`` from a ``.pt`` or ``.onnx`` YOLO weight file."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pt":
        from ultralytics import YOLO

        model = YOLO(str(path), task="detect")
        names = _parse_names_metadata(getattr(model, "names", {}))
        is_generic = bool(names) and all(v.isdigit() or v.startswith("class") for v in names.values())
        if is_generic and ("sunxds" in path.stem.lower() or len(names) == 10):
            return {i: SUNXDS_CLASS_NAMES.get(i, v) for i, v in names.items()}
        return names or {0: "target"}

    if suffix == ".onnx":
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        session = ort.InferenceSession(str(path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        meta = session.get_modelmeta().custom_metadata_map or {}
        names = _parse_names_metadata(meta.get("names") or meta.get("classes"))
        is_generic = bool(names) and all(v.isdigit() or v.startswith("class") for v in names.values())

        if not names or is_generic:
            num_cls = len(names) if names else _infer_num_classes_from_onnx_output(session.get_outputs()[0].shape)
            if "sunxds" in path.stem.lower() or num_cls == 10:
                count = num_cls if num_cls > 0 else len(SUNXDS_CLASS_NAMES)
                return {i: SUNXDS_CLASS_NAMES.get(i, f"class_{i}") for i in range(count)}
            if num_cls > 0:
                return {i: f"class_{i}" for i in range(num_cls)}
        return names or {0: "target"}

    raise ValueError(f"Unsupported model format '{suffix}'. Please select a .pt or .onnx file.")


def auto_map_classes(names: dict[int, str]) -> ClassMapping:
    """Automatically map YOLO class names to semantic ``head``, ``body``, and ``enemy`` roles.

    Defaults to the first detected class if no semantic keywords match.
    """
    head_ids: list[int] = []
    body_ids: list[int] = []
    enemy_ids: list[int] = []

    ignore_tokens = {"weapon", "gun", "outline", "dead", "corpse", "smoke", "fire", "grenade", "ally", "teammate"}
    head_tokens = {"head", "headshot", "enemy_head", "ct_head", "t_head"}
    body_tokens = {"body", "torso", "chest", "stomach"}
    enemy_tokens = {
        "player",
        "enemy",
        "bot",
        "person",
        "human",
        "target",
        "ct",
        "t",
        "terrorist",
        "counter",
        "hideout_target_human",
    }

    for idx, raw_label in sorted(names.items()):
        label = raw_label.strip().lower()
        tokens = set(label.replace("-", "_").split("_")) | {label}
        if tokens & ignore_tokens and "hideout_target_human" not in label:
            continue
        if tokens & head_tokens or "head" in label:
            head_ids.append(idx)
        elif tokens & body_tokens or "torso" in label:
            body_ids.append(idx)
        elif tokens & enemy_tokens:
            enemy_ids.append(idx)

    if not head_ids and not body_ids and not enemy_ids and names:
        first_idx = sorted(names.keys())[0]
        enemy_ids.append(first_idx)

    return ClassMapping(head=head_ids, body=body_ids, enemy=enemy_ids)


# ---------------------------------------------------------------------------
# Camera Motion Estimator (background optical shift per frame)
# ---------------------------------------------------------------------------


class CameraMotionEstimator:
    """Overlay-resistant camera motion & duplicate-encoder-frame estimator for 60 FPS VODs.

    Designed specifically for YouTube / Twitch 60 FPS clips of high-FPS gameplay:
    - Detects repeated OBS / 30-in-60 encoder frames so frozen duplicate frames never
      pollute velocity/jerk derivatives.
    - Masks out common static 2D stream overlays (minimap, killfeed, bottom weapon
      viewmodel/facecam/HUD, and center crosshair target zone).
    - Combines pyramidal Lucas-Kanade corner tracking (for large 200-600 px single-frame
      60Hz snaps, rejecting static overlay corners via median filtering) with masked
      phase correlation fallback on low-texture walls/sky.
    """

    def __init__(self, work_w: int = 320, work_h: int = 180) -> None:
        self.work_w = work_w
        self.work_h = work_h
        self._prev_u8: np.ndarray | None = None
        self._prev_float: np.ndarray | None = None

        # Masked window for phaseCorrelate fallback
        self._window = cv2.createHanningWindow((work_w, work_h), cv2.CV_32F)
        cx, cy = work_w // 2, work_h // 2
        rw, rh = work_w // 7, work_h // 7
        self._window[cy - rh : cy + rh, cx - rw : cx + rw] *= 0.10
        # Attenuate bottom 24% (gun viewmodel / HUD / facecam) & top 10% (minimap / killfeed)
        self._window[int(work_h * 0.76) :, :] *= 0.10
        self._window[: int(work_h * 0.10), :] *= 0.20

        # Binary feature mask for PyrLK in the clean 3D world ring
        self._feature_mask = np.zeros((work_h, work_w), dtype=np.uint8)
        x_pad = int(work_w * 0.10)
        y_top = int(work_h * 0.12)
        y_bot = int(work_h * 0.74)
        self._feature_mask[y_top:y_bot, x_pad : work_w - x_pad] = 255
        self._feature_mask[cy - rh : cy + rh, cx - rw : cx + rw] = 0

    def reset(self) -> None:
        self._prev_u8 = None
        self._prev_float = None

    def update_with_dup_check(self, frame_bgr: np.ndarray) -> tuple[tuple[float, float], bool]:
        """Return ``((cam_dx, cam_dy), is_duplicate_frame)``."""
        h, w = frame_bgr.shape[:2]
        small_u8 = cv2.cvtColor(
            cv2.resize(frame_bgr, (self.work_w, self.work_h), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        small_f32 = small_u8.astype(np.float32)

        if self._prev_u8 is None or self._prev_float is None:
            self._prev_u8 = small_u8
            self._prev_float = small_f32
            return ((0.0, 0.0), False)

        # 1. Detect OBS / YouTube / Twitch duplicate repeated encoder frames
        abs_diff = np.abs(small_f32 - self._prev_float)
        mean_diff = float(np.mean(abs_diff))
        p995_diff = float(np.percentile(abs_diff, 99.5))
        if mean_diff < 0.85 and p995_diff < 4.5:
            # Keep _prev_u8/_prev_float anchored to the last unique frame
            return ((0.0, 0.0), True)

        scale_x = w / float(self.work_w)
        scale_y = h / float(self.work_h)

        # 2. Primary: Global 3D-world-band template correlation with parabolic sub-pixel refinement
        #    Uses upper-mid viewport [y=24..76, x=95..225] which avoids top-left/right minimap/killfeed,
        #    bottom gun/HUD/Twitch facecam, and center crosshair target, while searching ±510 px @ 1080p!
        cam_shift: tuple[float, float] | None = None
        tpl = self._prev_u8[24:76, 95:225]
        if float(np.std(tpl)) >= 3.5:
            roi = small_u8[4:108, 10:310]
            corr_map = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(corr_map)
            if max_val >= 0.42:
                mx, my = max_loc
                sub_x, sub_y = float(mx), float(my)
                ch_h, ch_w = corr_map.shape
                if 0 < mx < ch_w - 1:
                    c_l, c_m, c_r = float(corr_map[my, mx - 1]), float(corr_map[my, mx]), float(corr_map[my, mx + 1])
                    denom = c_l - 2.0 * c_m + c_r
                    if abs(denom) > 1e-6:
                        sub_x += max(-0.5, min(0.5, 0.5 * (c_l - c_r) / denom))
                if 0 < my < ch_h - 1:
                    c_u, c_m, c_d = float(corr_map[my - 1, mx]), float(corr_map[my, mx]), float(corr_map[my + 1, mx])
                    denom = c_u - 2.0 * c_m + c_d
                    if abs(denom) > 1e-6:
                        sub_y += max(-0.5, min(0.5, 0.5 * (c_u - c_d) / denom))
                # Zero-shift origin of tpl(95, 24) inside roi(10, 4) is (85.0, 20.0)
                dx_small = sub_x - 85.0
                dy_small = sub_y - 20.0
                cam_shift = (-dx_small * scale_x, -dy_small * scale_y)

        # 3. Fallback: Masked phase correlation on featureless sky/smoke frames
        if cam_shift is None:
            (shift_x, shift_y), response = cv2.phaseCorrelate(self._prev_float, small_f32, self._window)
            if response >= 0.05:
                cam_shift = (-float(shift_x) * scale_x, -float(shift_y) * scale_y)
            else:
                cam_shift = (0.0, 0.0)

        self._prev_u8 = small_u8
        self._prev_float = small_f32
        return (cam_shift, False)

    def update(self, frame_bgr: np.ndarray) -> tuple[float, float]:
        """Return ``(cam_dx, cam_dy)`` pixel shift of the scene between previous and current frame."""
        shift, _ = self.update_with_dup_check(frame_bgr)
        return shift


# ---------------------------------------------------------------------------
# Two-Stage ByteTrack Multi-Object Tracker (with camera-shift compensation)
# ---------------------------------------------------------------------------


class _KalmanTrack:
    """Constant-velocity bounding-box track used by ``ByteTrackerEngine``."""

    def __init__(self, track_id: int, bbox: np.ndarray, class_id: int, conf: float, frame_idx: int) -> None:
        self.track_id = track_id
        self.class_id = class_id
        self.conf = conf
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.last_frame = frame_idx
        self.activated = conf >= 0.25
        # Preserve exact unsmoothed YOLO measurement so 1-frame 60Hz snaps are never smeared by Kalman lag
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if x2 <= x1:
            x2 = x1 + 2.0
        if y2 <= y1:
            y2 = y1 + 2.0
        self.last_measured_bbox = np.array([x1, y1, x2, y2], dtype=np.float64)

        # State: [cx, cy, w, h, vx, vy, vw, vh]
        cx, cy, w, h = self._xyxy_to_cxcywh(bbox)
        self.mean = np.array([cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.cov = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 50.0, 50.0])

        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0
        self._H = np.eye(4, 8, dtype=np.float64)
        self._Q = np.diag([2.0, 2.0, 2.0, 2.0, 12.0, 12.0, 4.0, 4.0])
        self._R = np.diag([4.0, 4.0, 6.0, 6.0])

    @staticmethod
    def _xyxy_to_cxcywh(bbox: np.ndarray) -> tuple[float, float, float, float]:
        w = max(2.0, float(bbox[2] - bbox[0]))
        h = max(2.0, float(bbox[3] - bbox[1]))
        cx = float(bbox[0]) + 0.5 * w
        cy = float(bbox[1]) + 0.5 * h
        return cx, cy, w, h

    @property
    def xyxy(self) -> np.ndarray:
        cx, cy, w, h = self.mean[:4]
        w = max(2.0, w)
        h = max(2.0, h)
        return np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float64)

    def predict(self, cam_shift: tuple[float, float] = (0.0, 0.0)) -> None:
        # Camera panning right (+cam_dx) shifts screen-space targets left (-cam_dx)
        self.mean[0] -= cam_shift[0]
        self.mean[1] -= cam_shift[1]
        self.mean = self._F @ self.mean
        self.cov = self._F @ self.cov @ self._F.T + self._Q
        self.age += 1
        self.time_since_update += 1

    def update(self, bbox: np.ndarray, class_id: int, conf: float, frame_idx: int) -> None:
        z = np.array(self._xyxy_to_cxcywh(bbox), dtype=np.float64)
        y = z - (self._H @ self.mean)
        s = self._H @ self.cov @ self._H.T + self._R
        k = self.cov @ self._H.T @ np.linalg.inv(s)
        self.mean = self.mean + (k @ y)
        self.cov = (np.eye(8) - k @ self._H) @ self.cov

        self.class_id = class_id
        self.conf = conf
        self.hits += 1
        self.time_since_update = 0
        self.last_frame = frame_idx
        self.activated = True
        x1, y1, x2, y2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        if x2 <= x1:
            x2 = x1 + 2.0
        if y2 <= y1:
            y2 = y1 + 2.0
        self.last_measured_bbox = np.array([x1, y1, x2, y2], dtype=np.float64)


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Vectorized pairwise IoU matrix of shape ``(len(boxes_a), len(boxes_b))``."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(1.0, (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1]))
    area_b = np.maximum(1.0, (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1]))
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-6)


class ByteTrackerEngine:
    """Two-stage ByteTrack multi-object tracker tailored for FPS video streams."""

    def __init__(
        self,
        high_thresh: float = 0.35,
        low_thresh: float = 0.14,
        max_time_lost: int = 30,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.max_time_lost = max_time_lost
        self._tracks: list[_KalmanTrack] = []
        self._next_id = 1

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1

    def _associate(
        self,
        tracks: list[_KalmanTrack],
        det_boxes: np.ndarray,
        det_classes: np.ndarray,
        max_cost: float,
        frame_diag: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or len(det_boxes) == 0:
            return [], list(range(len(tracks))), list(range(len(det_boxes)))

        trk_boxes = np.array([t.xyxy for t in tracks], dtype=np.float64)
        iou = _iou_matrix(trk_boxes, det_boxes)

        # Combine IoU with normalized center-distance proximity so rapid FPS flicks stay associated
        trk_centers = 0.5 * (trk_boxes[:, :2] + trk_boxes[:, 2:4])
        det_centers = 0.5 * (det_boxes[:, :2] + det_boxes[:, 2:4])
        dist = np.linalg.norm(trk_centers[:, None, :] - det_centers[None, :, :], axis=-1)
        norm_dist = np.clip(dist / max(frame_diag * 0.16, 120.0), 0.0, 1.5)

        cost = (1.0 - iou) * 0.7 + norm_dist * 0.3

        # Penalize incompatible semantic group (e.g. head vs full player body)
        for ti, trk in enumerate(tracks):
            for di, cls_id in enumerate(det_classes):
                if trk.class_id != int(cls_id):
                    cost[ti, di] += 0.35

        row_ind, col_ind = linear_sum_assignment(cost)
        matches: list[tuple[int, int]] = []
        unmatched_tracks = set(range(len(tracks)))
        unmatched_dets = set(range(len(det_boxes)))

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] <= max_cost:
                matches.append((int(r), int(c)))
                unmatched_tracks.discard(int(r))
                unmatched_dets.discard(int(c))

        return matches, sorted(unmatched_tracks), sorted(unmatched_dets)

    def update(
        self,
        boxes_xyxy: np.ndarray,
        confs: np.ndarray,
        class_ids: np.ndarray,
        frame_idx: int,
        frame_shape: tuple[int, int],
        cam_shift: tuple[float, float] = (0.0, 0.0),
    ) -> list[tuple[int, np.ndarray, float, int]]:
        """Associate frame detections and return ``[(track_id, xyxy, conf, class_id), ...]``."""
        frame_h, frame_w = frame_shape
        frame_diag = math.hypot(frame_w, frame_h)

        for trk in self._tracks:
            trk.predict(cam_shift=cam_shift)

        if len(boxes_xyxy) == 0:
            self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_time_lost]
            return []

        # Strip any NaN/Inf boxes or confidences before Hungarian assignment
        finite_mask = np.isfinite(confs) & np.all(np.isfinite(boxes_xyxy), axis=1)
        if not np.all(finite_mask):
            boxes_xyxy = boxes_xyxy[finite_mask]
            confs = confs[finite_mask]
            class_ids = class_ids[finite_mask]
            if len(boxes_xyxy) == 0:
                self._tracks = [t for t in self._tracks if t.time_since_update <= self.max_time_lost]
                return []

        high_mask = confs >= self.high_thresh
        low_mask = (confs >= self.low_thresh) & (~high_mask)

        high_boxes, high_confs, high_cls = boxes_xyxy[high_mask], confs[high_mask], class_ids[high_mask]
        low_boxes, low_confs, low_cls = boxes_xyxy[low_mask], confs[low_mask], class_ids[low_mask]

        active_tracks = [t for t in self._tracks if t.activated]
        unconfirmed_tracks = [t for t in self._tracks if not t.activated]

        # Stage 1: Match active tracks with high-confidence detections
        matches_1, u_trk_1, u_det_high = self._associate(
            active_tracks, high_boxes, high_cls, max_cost=0.82, frame_diag=frame_diag
        )
        for ti, di in matches_1:
            active_tracks[ti].update(high_boxes[di], int(high_cls[di]), float(high_confs[di]), frame_idx)

        # Stage 2: Match remaining recently-seen tracks with low-confidence local detections FIRST
        # so confidence dips (0.14-0.34) stay anchored in-place instead of jumping across the screen
        rem_trk_indices = [i for i in u_trk_1 if active_tracks[i].time_since_update <= 4]
        rem_tracks = [active_tracks[i] for i in rem_trk_indices]
        matches_2, _, _ = self._associate(
            rem_tracks, low_boxes, low_cls, max_cost=0.65, frame_diag=frame_diag
        )
        matched_stage2_orig: set[int] = set()
        for ti, di in matches_2:
            rem_tracks[ti].update(low_boxes[di], int(low_cls[di]), float(low_confs[di]), frame_idx)
            matched_stage2_orig.add(rem_trk_indices[ti])
        if matched_stage2_orig:
            u_trk_1 = [i for i in u_trk_1 if i not in matched_stage2_orig]

        # Stage 1b (60 FPS Fast-Snap Gate): Associate freshly-moved active tracks across large 1-frame snaps
        # Only allow long-distance zero-IoU jumps when the camera actually panned/snapped (or within 15% diag)
        cam_mag = math.hypot(cam_shift[0], cam_shift[1])
        max_snap_reach = max(frame_diag * 0.50, 200.0) if cam_mag >= 18.0 else max(frame_diag * 0.15, 90.0)
        if u_trk_1 and u_det_high:
            snap_trk_indices = [ti for ti in u_trk_1 if active_tracks[ti].time_since_update <= 2]
            if snap_trk_indices:
                s_trks = [active_tracks[ti] for ti in snap_trk_indices]
                s_boxes = high_boxes[u_det_high]
                s_cls = high_cls[u_det_high]
                cost_snap = np.full((len(s_trks), len(u_det_high)), 9.9, dtype=np.float64)
                for si, trk in enumerate(s_trks):
                    tcx, tcy, tw, th = trk.mean[:4]
                    t_area = max(4.0, tw * th)
                    for dj, det_box in enumerate(s_boxes):
                        if trk.class_id != int(s_cls[dj]):
                            continue
                        dw = max(2.0, float(det_box[2] - det_box[0]))
                        dh = max(2.0, float(det_box[3] - det_box[1]))
                        area_ratio = (dw * dh) / t_area
                        if not (0.40 <= area_ratio <= 2.50):
                            continue
                        dcx = 0.5 * float(det_box[0] + det_box[2])
                        dcy = 0.5 * float(det_box[1] + det_box[3])
                        dist_norm = math.hypot(dcx - tcx, dcy - tcy) / max_snap_reach
                        if dist_norm <= 1.0:
                            cost_snap[si, dj] = dist_norm
                r_ind, c_ind = linear_sum_assignment(cost_snap)
                matched_u_trk: set[int] = set()
                matched_u_det: set[int] = set()
                for r_i, c_i in zip(r_ind, c_ind):
                    if cost_snap[r_i, c_i] <= 1.0:
                        orig_ti = snap_trk_indices[int(r_i)]
                        orig_di = u_det_high[int(c_i)]
                        active_tracks[orig_ti].update(
                            high_boxes[orig_di], int(high_cls[orig_di]), float(high_confs[orig_di]), frame_idx
                        )
                        matched_u_trk.add(orig_ti)
                        matched_u_det.add(orig_di)
                if matched_u_trk:
                    u_trk_1 = [ti for ti in u_trk_1 if ti not in matched_u_trk]
                    u_det_high = [di for di in u_det_high if di not in matched_u_det]

        # Stage 3: Match unconfirmed tracks with unmatched high-confidence detections
        rem_high_boxes = high_boxes[u_det_high]
        rem_high_confs = high_confs[u_det_high]
        rem_high_cls = high_cls[u_det_high]
        matches_3, u_unconf, u_rem_high = self._associate(
            unconfirmed_tracks, rem_high_boxes, rem_high_cls, max_cost=0.72, frame_diag=frame_diag
        )
        for ti, di in matches_3:
            unconfirmed_tracks[ti].update(
                rem_high_boxes[di], int(rem_high_cls[di]), float(rem_high_confs[di]), frame_idx
            )

        # Spawn new tracks from remaining high-confidence detections
        new_tracks: list[_KalmanTrack] = []
        for di in u_rem_high:
            trk = _KalmanTrack(
                track_id=self._next_id,
                bbox=rem_high_boxes[di],
                class_id=int(rem_high_cls[di]),
                conf=float(rem_high_confs[di]),
                frame_idx=frame_idx,
            )
            trk.activated = True
            self._next_id += 1
            new_tracks.append(trk)

        # Prune expired tracks
        kept_unconf = [unconfirmed_tracks[i] for i in matches_3_indices(matches_3)]
        surviving = [t for t in active_tracks if t.time_since_update <= self.max_time_lost]
        self._tracks = surviving + kept_unconf + new_tracks

        # Return exact measured bbox on matched frames (avoiding Kalman smoothing lag on fast snaps)
        outputs: list[tuple[int, np.ndarray, float, int]] = []
        for trk in self._tracks:
            if trk.time_since_update == 0:
                outputs.append((trk.track_id, trk.last_measured_bbox, trk.conf, trk.class_id))
        return outputs


def matches_3_indices(matches: list[tuple[int, int]]) -> list[int]:
    return [ti for ti, _ in matches]


# ---------------------------------------------------------------------------
# Unified YOLO (.pt / .onnx) + ByteTrack Detector
# ---------------------------------------------------------------------------


def _letterbox_bgr(
    image: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize and pad BGR image while preserving aspect ratio for YOLO ONNX inference."""
    h, w = max(1, image.shape[0]), max(1, image.shape[1])
    target_h, target_w = new_shape
    scale = min(target_w / float(w), target_h / float(h))
    new_unpad_w = max(1, min(target_w, int(round(w * scale))))
    new_unpad_h = max(1, min(target_h, int(round(h * scale))))

    dw = (target_w - new_unpad_w) / 2.0
    dh = (target_h - new_unpad_h) / 2.0

    if (w, h) != (new_unpad_w, new_unpad_h):
        resized = cv2.resize(image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)
    else:
        resized = image

    top = max(0, int(math.floor(dh)))
    bottom = max(0, target_h - new_unpad_h - top)
    left = max(0, int(math.floor(dw)))
    right = max(0, target_w - new_unpad_w - left)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return padded, scale, (float(left), float(top))


class YoloDetector:
    """Unified YOLOv8 detector supporting ``.pt`` (Ultralytics) and ``.onnx`` (ONNX Runtime) with ByteTrack."""

    def __init__(
        self,
        model_path: str | Path,
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YOLO model not found: {self.model_path}")

        self.conf_thresh = float(conf_thresh)
        self.iou_thresh = float(iou_thresh)
        self.low_conf_thresh = min(0.14, self.conf_thresh * 0.5)
        self.backend = self.model_path.suffix.lower()

        self._pt_model: Any = None
        self._ort_session: Any = None
        self._ort_input_name: str = ""
        self._ort_input_hw: tuple[int, int] = (640, 640)
        self._ort_fp16: bool = False

        self.names: dict[int, str] = inspect_model_classes(self.model_path)
        self.tracker = ByteTrackerEngine(
            high_thresh=self.conf_thresh,
            low_thresh=self.low_conf_thresh,
        )
        self.cam_estimator = CameraMotionEstimator()
        self._last_boxes: list[DetectedBox] = []
        self._load_backend()

    def _load_backend(self) -> None:
        if self.backend == ".pt":
            from ultralytics import YOLO

            self._pt_model = YOLO(str(self.model_path), task="detect")
        elif self.backend == ".onnx":
            import onnxruntime as ort

            available = ort.get_available_providers()
            providers: list[str] = []
            for preferred in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
                if preferred in available:
                    providers.append(preferred)
            if not providers:
                providers = ["CPUExecutionProvider"]

            sess_opts = ort.SessionOptions()
            sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_session = ort.InferenceSession(
                str(self.model_path), sess_options=sess_opts, providers=providers
            )
            inp = self._ort_session.get_inputs()[0]
            self._ort_input_name = inp.name
            self._ort_fp16 = "float16" in str(inp.type).lower()
            shape = inp.shape
            if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int) and shape[2] > 0:
                self._ort_input_hw = (int(shape[2]), int(shape[3]))
            elif "320" in self.model_path.stem:
                self._ort_input_hw = (320, 320)
        else:
            raise ValueError(f"Unsupported model extension '{self.backend}'. Expected .pt or .onnx.")

    def reset_state(self) -> None:
        """Reset ByteTrack IDs and camera motion state before analyzing a new video."""
        self.tracker.reset()
        self.cam_estimator.reset()
        self._last_boxes = []

    def _infer_pt_raw(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        results = self._pt_model.predict(
            source=frame_bgr,
            conf=self.low_conf_thresh,
            iou=self.iou_thresh,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return (
                np.empty((0, 4), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
            )
        b = results[0].boxes
        xyxy = b.xyxy.detach().cpu().numpy().astype(np.float64)
        confs = b.conf.detach().cpu().numpy().astype(np.float64)
        cls_ids = b.cls.detach().cpu().numpy().astype(np.int64)
        return xyxy, confs, cls_ids

    def _infer_onnx_raw(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        orig_h, orig_w = frame_bgr.shape[:2]
        padded, scale, (dw, dh) = _letterbox_bgr(frame_bgr, self._ort_input_hw)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.transpose(2, 0, 1)[None, ...]  # (1, 3, H, W)
        dtype = np.float16 if self._ort_fp16 else np.float32
        blob = np.ascontiguousarray(blob, dtype=dtype) / dtype(255.0)

        outputs = self._ort_session.run(None, {self._ort_input_name: blob})
        pred = np.asarray(outputs[0], dtype=np.float32)

        # Case 1: End-to-end NMS output [1, N, 6] -> [x1, y1, x2, y2, conf, cls]
        if pred.ndim == 3 and pred.shape[-1] == 6 and pred.shape[1] <= 1000:
            rows = pred[0]
            mask = rows[:, 4] >= self.low_conf_thresh
            rows = rows[mask]
            if len(rows) == 0:
                return (
                    np.empty((0, 4), dtype=np.float64),
                    np.empty((0,), dtype=np.float64),
                    np.empty((0,), dtype=np.int64),
                )
            xyxy = rows[:, :4].astype(np.float64)
            xyxy[:, [0, 2]] = np.clip((xyxy[:, [0, 2]] - dw) / scale, 0.0, orig_w)
            xyxy[:, [1, 3]] = np.clip((xyxy[:, [1, 3]] - dh) / scale, 0.0, orig_h)
            return xyxy, rows[:, 4].astype(np.float64), rows[:, 5].astype(np.int64)

        # Case 2: Standard YOLOv8 output [1, 4 + nc, anchors] or [1, anchors, 4 + nc]
        if pred.ndim == 3:
            pred = pred[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # -> (anchors, 4 + nc)

        boxes_cxcywh = pred[:, :4]
        scores_all = pred[:, 4:]
        cls_ids = np.argmax(scores_all, axis=1)
        confs = scores_all[np.arange(len(scores_all)), cls_ids]

        keep = confs >= self.low_conf_thresh
        if not np.any(keep):
            return (
                np.empty((0, 4), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
            )

        boxes_cxcywh = boxes_cxcywh[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        # Convert cx, cy, w, h -> top-left x, y, w, h for OpenCV NMSBoxes
        x_tl = boxes_cxcywh[:, 0] - 0.5 * boxes_cxcywh[:, 2]
        y_tl = boxes_cxcywh[:, 1] - 0.5 * boxes_cxcywh[:, 3]
        nms_boxes = np.stack([x_tl, y_tl, boxes_cxcywh[:, 2], boxes_cxcywh[:, 3]], axis=1).tolist()
        indices = cv2.dnn.NMSBoxes(nms_boxes, confs.tolist(), self.low_conf_thresh, self.iou_thresh)
        if len(indices) == 0:
            return (
                np.empty((0, 4), dtype=np.float64),
                np.empty((0,), dtype=np.float64),
                np.empty((0,), dtype=np.int64),
            )

        idx_arr = np.asarray(indices).reshape(-1)
        boxes_cxcywh = boxes_cxcywh[idx_arr]
        confs = confs[idx_arr].astype(np.float64)
        cls_ids = cls_ids[idx_arr].astype(np.int64)

        x1 = np.clip((boxes_cxcywh[:, 0] - 0.5 * boxes_cxcywh[:, 2] - dw) / scale, 0.0, orig_w)
        y1 = np.clip((boxes_cxcywh[:, 1] - 0.5 * boxes_cxcywh[:, 3] - dh) / scale, 0.0, orig_h)
        x2 = np.clip((boxes_cxcywh[:, 0] + 0.5 * boxes_cxcywh[:, 2] - dw) / scale, 0.0, orig_w)
        y2 = np.clip((boxes_cxcywh[:, 1] + 0.5 * boxes_cxcywh[:, 3] - dh) / scale, 0.0, orig_h)
        xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float64)
        return xyxy, confs, cls_ids

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        fps: float,
        timestamp: float | None = None,
    ) -> RawFrameInference:
        """Run YOLO detection, camera shift estimation, and ByteTrack ID assignment on one frame."""
        ts = float(timestamp) if (timestamp is not None and math.isfinite(timestamp)) else (frame_idx / max(fps, 1.0))
        cam_shift, is_dup = self.cam_estimator.update_with_dup_check(frame_bgr)

        # Fast-path genuine OBS / YouTube / Twitch repeated encoder frames without advancing Kalman drift
        if is_dup and frame_idx > 0:
            return RawFrameInference(
                frame_idx=frame_idx,
                timestamp=ts,
                boxes=list(self._last_boxes),
                camera_delta=(0.0, 0.0),
                is_duplicate=True,
            )

        if self.backend == ".pt":
            xyxy, confs, cls_ids = self._infer_pt_raw(frame_bgr)
        else:
            xyxy, confs, cls_ids = self._infer_onnx_raw(frame_bgr)

        tracked = self.tracker.update(
            boxes_xyxy=xyxy,
            confs=confs,
            class_ids=cls_ids,
            frame_idx=frame_idx,
            frame_shape=frame_bgr.shape[:2],
            cam_shift=cam_shift,
        )

        boxes: list[DetectedBox] = []
        for track_id, box_arr, conf, cls_id in tracked:
            x1, y1, x2, y2 = (float(box_arr[0]), float(box_arr[1]), float(box_arr[2]), float(box_arr[3]))
            cx = 0.5 * (x1 + x2)
            cy = 0.5 * (y1 + y2)
            boxes.append(
                DetectedBox(
                    track_id=int(track_id),
                    class_id=int(cls_id),
                    class_name=self.names.get(int(cls_id), f"class_{cls_id}"),
                    conf=float(conf),
                    bbox=(x1, y1, x2, y2),
                    center=(cx, cy),
                )
            )

        self._last_boxes = boxes
        return RawFrameInference(
            frame_idx=frame_idx,
            timestamp=ts,
            boxes=boxes,
            camera_delta=cam_shift,
            is_duplicate=False,
        )
