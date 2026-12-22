"""Kinematic telemetry engine, 3-tier anomaly detector, risk scorer, and synthetic self-test.

Computes resolution- and framerate-normalized aim kinematics relative to the
calibrated crosshair and classifies suspicious intervals into RED, ORANGE, and
YELLOW review flags.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from app.config import AppConfig, ClassMapping
from app.core.detector import DetectedBox, RawFrameInference

logger = logging.getLogger(__name__)

REF_DIAG_1080P = math.hypot(1920.0, 1080.0)

SEVERITY_RED = "RED"
SEVERITY_ORANGE = "ORANGE"
SEVERITY_YELLOW = "YELLOW"

SEVERITY_ORDER = {SEVERITY_RED: 3, SEVERITY_ORANGE: 2, SEVERITY_YELLOW: 1}


@dataclass
class FrameTelemetry:
    """Computed per-frame kinematic telemetry and active target state."""

    frame_idx: int
    timestamp: float
    boxes: list[DetectedBox]
    active_target: DetectedBox | None
    crosshair: tuple[float, float]
    distance_px: float | None  # Euclidean px from crosshair to active target center
    approach_vel_px_s: float  # -d(distance)/dt in px/s (+ closing onto target)
    speed_px_s: float  # 2D relative crosshair-to-target speed in px/s
    accel_px_s2: float  # d(approach_vel)/dt in px/s^2
    jerk_px_s3: float  # d(accel)/dt in px/s^3
    linearity_ratio: float | None  # [0..1] straightness over recent flick window
    lock_frames: int  # Consecutive frames within lock_radius_px on moving target
    target_world_speed_px_s: float = 0.0
    active_severity: str | None = None
    active_label: str | None = None


@dataclass
class FlaggedEvent:
    """Single flagged aim anomaly surfaced in the Inspector and timeline."""

    event_id: str
    severity: str  # "RED" | "ORANGE" | "YELLOW"
    anomaly_type: str  # "hard_snap" | "zero_jerk_stop" | "pixel_lock" | "linear_path" | "fast_acquisition"
    label: str
    timestamp: float
    start_frame: int
    peak_frame: int
    end_frame: int
    track_id: int
    key_metric: str
    metrics: dict[str, float] = field(default_factory=dict)
    status: str = "unreviewed"  # "unreviewed" | "confirmed" | "false_positive"
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "severity": self.severity,
            "anomaly_type": self.anomaly_type,
            "label": self.label,
            "timestamp": round(float(self.timestamp), 4),
            "start_frame": int(self.start_frame),
            "peak_frame": int(self.peak_frame),
            "end_frame": int(self.end_frame),
            "track_id": int(self.track_id),
            "key_metric": self.key_metric,
            "metrics": {k: round(float(v), 4) for k, v in self.metrics.items()},
            "status": self.status,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlaggedEvent:
        return cls(
            event_id=str(data["event_id"]),
            severity=str(data["severity"]),
            anomaly_type=str(data["anomaly_type"]),
            label=str(data["label"]),
            timestamp=float(data["timestamp"]),
            start_frame=int(data["start_frame"]),
            peak_frame=int(data["peak_frame"]),
            end_frame=int(data["end_frame"]),
            track_id=int(data.get("track_id", -1)),
            key_metric=str(data.get("key_metric", "")),
            metrics={str(k): float(v) for k, v in (data.get("metrics") or {}).items()},
            status=str(data.get("status", "unreviewed")),
            note=str(data.get("note", "")),
        )


@dataclass
class AnalysisResult:
    """Complete analysis session state (cached raw detections + scored telemetry)."""

    video_path: str
    model_path: str
    width: int
    height: int
    fps: float
    duration_sec: float
    crosshair: tuple[float, float]
    yolo_conf: float
    available_classes: dict[int, str]
    raw_frames: list[RawFrameInference]
    frames: list[FrameTelemetry]
    events: list[FlaggedEvent]
    risk_score: int
    duplicate_frames: int = 0
    _frame_pos_map: dict[int, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._frame_pos_map = {ft.frame_idx: idx for idx, ft in enumerate(self.frames)}

    @property
    def clip_start_sec(self) -> float:
        return self.frames[0].timestamp if self.frames else 0.0

    @property
    def clip_end_sec(self) -> float:
        return self.frames[-1].timestamp if self.frames else 0.0

    def frame_at(self, video_frame_idx: int) -> FrameTelemetry | None:
        """Return ``FrameTelemetry`` for ``video_frame_idx`` (or ``None`` if outside analyzed subclip)."""
        pos = self._frame_pos_map.get(int(video_frame_idx))
        return self.frames[pos] if pos is not None else None

    def trail_ending_at(self, video_frame_idx: int, window: int = 16) -> list[FrameTelemetry]:
        """Return up to ``window + 1`` contiguous analyzed frames ending at ``video_frame_idx``."""
        pos = self._frame_pos_map.get(int(video_frame_idx))
        if pos is None:
            return []
        return self.frames[max(0, pos - window) : pos + 1]

    @property
    def effective_fps(self) -> float:
        unique_cnt = max(0, len(self.raw_frames) - self.duplicate_frames)
        if self.duration_sec <= 1e-4 or unique_cnt == 0:
            return self.fps
        return min(self.fps, unique_cnt / self.duration_sec)

    def counts_by_severity(self, include_false_positives: bool = False) -> dict[str, int]:
        counts = {SEVERITY_RED: 0, SEVERITY_ORANGE: 0, SEVERITY_YELLOW: 0}
        for ev in self.events:
            if not include_false_positives and ev.status == "false_positive":
                continue
            if ev.severity in counts:
                counts[ev.severity] += 1
        return counts

    def recompute_risk_score(self) -> int:
        """Recalculate 0–100 Clip Risk Score honoring reviewer Confirm / False Positive flags."""
        self.risk_score = compute_clip_risk_score(self.events, self.duration_sec)
        return self.risk_score

    def telemetry_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(timestamps, velocities_px_s, distances_px)`` NumPy arrays for PyQtGraph."""
        n = len(self.frames)
        if n == 0:
            empty = np.zeros(0, dtype=np.float64)
            return empty, empty, empty
        ts = np.fromiter((f.timestamp for f in self.frames), dtype=np.float64, count=n)
        vel = np.fromiter((f.speed_px_s for f in self.frames), dtype=np.float64, count=n)
        dist = np.fromiter(
            (f.distance_px if f.distance_px is not None else np.nan for f in self.frames),
            dtype=np.float64,
            count=n,
        )
        return ts, vel, dist


def compute_clip_risk_score(events: list[FlaggedEvent], duration_sec: float) -> int:
    """Compute weighted 0–100 Clip Risk Score normalized by clip duration.

    Events marked ``false_positive`` contribute 0; events marked ``confirmed``
    receive a 1.15x confidence multiplier.
    """
    active = [e for e in events if e.status != "false_positive"]
    if not active:
        return 0

    base_weights = {
        SEVERITY_RED: 38.0,
        SEVERITY_ORANGE: 18.0,
        SEVERITY_YELLOW: 3.5,
    }

    weighted_sum = 0.0
    red_count = 0
    for ev in active:
        w = base_weights.get(ev.severity, 3.5)
        if ev.status == "confirmed":
            w *= 1.15
        weighted_sum += w
        if ev.severity == SEVERITY_RED:
            red_count += 1

    # Normalize against a 25-second reference window with gentle floor so short clips aren't over-inflated
    norm_factor = max(0.80, min(3.0, math.sqrt(max(duration_sec, 5.0) / 25.0)))
    density = weighted_sum / norm_factor

    # Exponential saturation curve mapping [0, inf) -> [0, 100]
    raw_score = 100.0 * (1.0 - math.exp(-density / 54.0))
    if red_count >= 1:
        raw_score = max(raw_score, 54.0)
    if red_count >= 2:
        raw_score = max(raw_score, 76.0)
    return int(round(max(0.0, min(100.0, raw_score))))


@dataclass
class _PerTrackKinematics:
    """Continuous kinematic history maintained independently for each ``track_id``."""

    track_id: int
    last_frame_idx: int
    last_timestamp: float
    last_box: DetectedBox
    last_dist: float
    last_rel: tuple[float, float]
    last_vel: float = 0.0
    last_speed_2d: float = 0.0
    last_accel: float = 0.0
    last_jerk: float = 0.0
    lock_streak: int = 0
    dist_history: list[tuple[int, float]] = field(default_factory=list)
    vel_history: list[tuple[int, float]] = field(default_factory=list)
    speed_history: list[tuple[int, float]] = field(default_factory=list)
    rel_history: list[tuple[int, float, float]] = field(default_factory=list)
    world_delta_history: list[tuple[float, float, float]] = field(default_factory=list)


def _select_active_target(
    candidates: list[tuple[DetectedBox, _PerTrackKinematics]],
    head_classes: set[int],
    crosshair: tuple[float, float],
    prev_track_id: int | None,
) -> tuple[DetectedBox, _PerTrackKinematics] | None:
    """Choose the primary active target relative to the crosshair."""
    if not candidates:
        return None
    ch_x, ch_y = crosshair
    best_pair: tuple[DetectedBox, _PerTrackKinematics] | None = None
    best_score = float("inf")

    for box, trk_kin in candidates:
        dist = math.hypot(box.center[0] - ch_x, box.center[1] - ch_y)
        score = dist
        # Prefer explicit head hitbox most, then derived upper-head anchor (-1), then body/enemy center
        if box.class_id in head_classes and dist < 95.0:
            score -= 16.0 if box.class_id >= 0 else 10.0
        # Subtle hysteresis for currently inspected track unless another target is clearly closer
        if prev_track_id is not None and box.track_id == prev_track_id:
            score -= 8.0
        if score < best_score:
            best_score = score
            best_pair = (box, trk_kin)

    return best_pair


def _compute_path_linearity(rel_points: list[tuple[float, float]], min_disp: float) -> float | None:
    """Compute ``net_distance / path_length`` over a trajectory segment ``rel_points``."""
    if len(rel_points) < 4:
        return None
    path_len = 0.0
    for i in range(1, len(rel_points)):
        dx = rel_points[i][0] - rel_points[i - 1][0]
        dy = rel_points[i][1] - rel_points[i - 1][1]
        path_len += math.hypot(dx, dy)
    if path_len < min_disp or path_len <= 1e-6:
        return None
    net_dx = rel_points[-1][0] - rel_points[0][0]
    net_dy = rel_points[-1][1] - rel_points[0][1]
    net_disp = math.hypot(net_dx, net_dy)
    return float(min(1.0, max(0.0, net_disp / path_len)))


@dataclass
class _TrackSample:
    """Kinematic state of a single ``track_id`` at frame list index ``seq_idx``."""

    seq_idx: int
    frame_idx: int
    timestamp: float
    box: DetectedBox
    dist: float
    rel_x: float
    rel_y: float
    approach_vel: float
    speed_2d: float
    accel: float
    jerk: float
    linearity: float | None
    lock_frames: int
    target_world_speed: float


class KinematicAnalyzer:
    """Stateless kinematic math and 3-tier FPS aim anomaly classifier."""

    @staticmethod
    def analyze(
        raw_frames: list[RawFrameInference],
        width: int,
        height: int,
        fps: float,
        config: AppConfig,
        video_path: str = "",
        model_path: str = "",
        available_classes: dict[int, str] | None = None,
        previous_events: list[FlaggedEvent] | None = None,
    ) -> AnalysisResult:
        """Compute per-frame kinematics, classify anomalies, and score clip risk."""
        fps = max(float(fps), 1.0)
        dt_default = 1.0 / fps
        width = max(int(width), 1)
        height = max(int(height), 1)
        if len(raw_frames) >= 2 and raw_frames[-1].timestamp >= raw_frames[0].timestamp:
            span = (raw_frames[-1].timestamp - raw_frames[0].timestamp) + dt_default
            duration_sec = max(len(raw_frames) / fps, span) if raw_frames[0].frame_idx == 0 else max(dt_default, span)
        else:
            duration_sec = (len(raw_frames) / fps) if raw_frames else 0.0

        dup_count = sum(1 for rf in raw_frames if getattr(rf, "is_duplicate", False))
        unique_count = max(1, len(raw_frames) - dup_count)
        eff_fps = min(fps, unique_count / duration_sec) if (duration_sec > 0.1 and len(raw_frames) >= 6) else fps

        # Resolution & effective-framerate normalization factors (reference: 1920x1080 @ 60 FPS)
        res_scale = max(0.35, math.hypot(width, height) / REF_DIAG_1080P)
        fps_scale = max(0.4, eff_fps / 60.0)

        ch_x = width / 2.0 + float(config.crosshair_offset_x)
        ch_y = height / 2.0 + float(config.crosshair_offset_y)
        crosshair = (ch_x, ch_y)

        # Infer available classes from detections if not supplied
        avail_cls: dict[int, str] = dict(available_classes or {})
        if not avail_cls:
            for rf in raw_frames:
                for b in rf.boxes:
                    avail_cls.setdefault(b.class_id, b.class_name)

        effective_mapping = config.class_mapping
        if not (effective_mapping.head or effective_mapping.body or effective_mapping.enemy) and avail_cls:
            from app.core.detector import auto_map_classes

            effective_mapping = auto_map_classes(avail_cls)

        allowed_ids = set(effective_mapping.active_class_ids(avail_cls))
        head_ids = set(effective_mapping.head)

        # Resolution- and FPS-scaled thresholds
        snap_dist_thresh = float(config.min_snap_dist_px) * res_scale
        snap_vel_thresh = float(config.min_snap_vel) * res_scale
        snap_hit_radius = float(config.snap_hit_radius_px) * res_scale
        lock_radius = float(config.lock_radius_px) * res_scale
        min_lock_frames = max(3, int(round(float(config.min_lock_frames) * fps_scale)))
        linearity_thresh = float(config.linearity_thresh)
        min_target_motion_vel = 65.0 * res_scale  # px/s sustained directional target/camera motion

        world_win = max(3, int(round(6 * fps_scale)))
        min_world_samples = max(2, int(round(3 * fps_scale)))
        rel_hist_cap = max(10, int(round(16 * fps_scale)))
        rel_lin_win = max(6, int(round(12 * fps_scale)))
        max_gap_frames = max(4, int(round(4 * fps_scale)))  # ~67 ms bridges brief muzzle-flash / reticle occlusions

        # Identify pinned 2D corner Picture-in-Picture streamer facecam tracks so they don't hijack active_target
        pip_facecam_tids: set[int] = set()
        if len(raw_frames) >= 24:
            trk_pts: dict[int, list[tuple[float, float]]] = {}
            for rf in raw_frames:
                for b in rf.boxes:
                    trk_pts.setdefault(b.track_id, []).append(b.center)
            for t_id, pts_list in trk_pts.items():
                if len(pts_list) < max(20, int(0.35 * len(raw_frames))):
                    continue
                xs = np.fromiter((p[0] for p in pts_list), dtype=np.float64, count=len(pts_list))
                ys = np.fromiter((p[1] for p in pts_list), dtype=np.float64, count=len(pts_list))
                mx, my = float(np.mean(xs)), float(np.mean(ys))
                in_overlay_border = (
                    mx < 0.27 * width or mx > 0.72 * width or my < 0.24 * height or my > 0.72 * height
                )
                spread_x = float(np.percentile(xs, 90) - np.percentile(xs, 10))
                spread_y = float(np.percentile(ys, 90) - np.percentile(ys, 10))
                if in_overlay_border and spread_x < 95.0 * res_scale and spread_y < 95.0 * res_scale:
                    pip_facecam_tids.add(t_id)

        telemetry: list[FrameTelemetry] = []
        track_states: dict[int, _PerTrackKinematics] = {}
        track_series: dict[int, dict[int, _TrackSample]] = {}
        prev_active_tid: int | None = None
        uniq_seq_idx = -1

        for seq_idx, rf in enumerate(raw_frames):
            is_dup = bool(getattr(rf, "is_duplicate", False)) and seq_idx > 0
            if not is_dup:
                uniq_seq_idx += 1

            candidates: list[tuple[DetectedBox, _PerTrackKinematics]] = []
            frame_samples: dict[int, _TrackSample] = {}

            display_boxes: list[DetectedBox] = []
            eval_boxes: list[DetectedBox] = []
            effective_head_ids = set(head_ids)
            real_head_centers = [
                b.center
                for b in rf.boxes
                if b.class_id in head_ids
                and b.conf >= config.yolo_conf
                and b.track_id not in pip_facecam_tids
                and not (b.width > 0.26 * width or b.height > 0.30 * height)
            ]

            for box in rf.boxes:
                if box.conf < config.yolo_conf:
                    continue
                if allowed_ids and box.class_id not in allowed_ids:
                    continue
                if box.track_id in pip_facecam_tids:
                    continue
                # Reject oversized full-screen talking-head webcam portraits (impossible in-game target geometry)
                if box.class_id in head_ids and (box.width > 0.26 * width or box.height > 0.30 * height):
                    continue
                if box.width > 0.58 * width or (box.width * box.height) > 0.42 * (width * height):
                    continue
                display_boxes.append(box)
                eval_boxes.append(box)
                # Add derived anatomical upper-head anchor (~13.5% from top of upright enemy bbox)
                # whenever no explicit head detection already overlaps this enemy on this frame
                if box.class_id not in head_ids and box.height >= 1.3 * box.width and box.height >= 24.0 * res_scale:
                    has_real_head = any(
                        (box.bbox[0] - 10.0 <= hcx <= box.bbox[2] + 10.0)
                        and (box.bbox[1] - 14.0 <= hcy <= box.bbox[1] + 0.45 * box.height)
                        for hcx, hcy in real_head_centers
                    )
                    if not has_real_head:
                        hx = box.center[0]
                        hy = box.bbox[1] + 0.135 * box.height
                        hr = max(6.0, 0.14 * box.width)
                        eval_boxes.append(
                            DetectedBox(
                                track_id=box.track_id + 100_000,
                                class_id=-1,
                                class_name=f"{box.class_name}:head",
                                conf=box.conf,
                                bbox=(hx - hr, hy - hr, hx + hr, hy + hr),
                                center=(hx, hy),
                            )
                        )
                        effective_head_ids.add(-1)

            for box in eval_boxes:
                tid = box.track_id
                rel_x = box.center[0] - ch_x
                rel_y = box.center[1] - ch_y
                dist = math.hypot(rel_x, rel_y)

                st = track_states.get(tid)
                # Carry forward previous kinematics smoothly on OBS / YouTube duplicate encoder frames
                if is_dup and st is not None:
                    pts_recent = [(px, py) for _, px, py in st.rel_history[-rel_lin_win:]]
                    linearity = _compute_path_linearity(pts_recent, min_disp=35.0 * res_scale)
                    net_wx = sum(w[0] for w in st.world_delta_history)
                    net_wy = sum(w[1] for w in st.world_delta_history)
                    net_wdt = max(sum(w[2] for w in st.world_delta_history), dt_default)
                    tw_speed = math.hypot(net_wx, net_wy) / net_wdt if st.world_delta_history else 0.0
                    sample = _TrackSample(
                        seq_idx=max(0, uniq_seq_idx),
                        frame_idx=rf.frame_idx,
                        timestamp=rf.timestamp,
                        box=box,
                        dist=dist,
                        rel_x=rel_x,
                        rel_y=rel_y,
                        approach_vel=st.last_vel,
                        speed_2d=st.last_speed_2d,
                        accel=st.last_accel,
                        jerk=st.last_jerk,
                        linearity=linearity,
                        lock_frames=st.lock_streak,
                        target_world_speed=tw_speed,
                    )
                    frame_samples[tid] = sample
                    candidates.append((box, st))
                    continue

                # Treat as continuous if seen within max_gap_frames (~33 ms of unique frames)
                if st is not None and 0 < (uniq_seq_idx - st.last_frame_idx) <= max_gap_frames:
                    dt = rf.timestamp - st.last_timestamp
                    if dt <= 1e-5:
                        dt = (1.0 / max(eff_fps, 1.0)) * (uniq_seq_idx - st.last_frame_idx)
                    approach_vel = (st.last_dist - dist) / dt
                    rel_step = math.hypot(rel_x - st.last_rel[0], rel_y - st.last_rel[1])
                    speed_2d = rel_step / dt
                    accel = (approach_vel - st.last_vel) / dt
                    jerk = (accel - st.last_accel) / dt

                    screen_dx = box.center[0] - st.last_box.center[0]
                    screen_dy = box.center[1] - st.last_box.center[1]
                    world_dx = screen_dx + rf.camera_delta[0]
                    world_dy = screen_dy + rf.camera_delta[1]
                    st.world_delta_history.append((world_dx, world_dy, dt))
                    if len(st.world_delta_history) > world_win:
                        st.world_delta_history.pop(0)
                    net_wx = sum(w[0] for w in st.world_delta_history)
                    net_wy = sum(w[1] for w in st.world_delta_history)
                    net_wdt = max(sum(w[2] for w in st.world_delta_history), dt_default)
                    target_world_speed = math.hypot(net_wx, net_wy) / net_wdt
                    lock_streak = st.lock_streak
                else:
                    st = _PerTrackKinematics(
                        track_id=tid,
                        last_frame_idx=uniq_seq_idx,
                        last_timestamp=rf.timestamp,
                        last_box=box,
                        last_dist=dist,
                        last_rel=(rel_x, rel_y),
                    )
                    track_states[tid] = st
                    approach_vel = 0.0
                    speed_2d = 0.0
                    accel = 0.0
                    jerk = 0.0
                    target_world_speed = math.hypot(rf.camera_delta[0], rf.camera_delta[1]) / dt_default
                    lock_streak = 0

                st.rel_history.append((uniq_seq_idx, -rel_x, -rel_y))
                if len(st.rel_history) > rel_hist_cap:
                    st.rel_history.pop(0)

                pts_recent = [(px, py) for _, px, py in st.rel_history[-rel_lin_win:]]
                linearity = _compute_path_linearity(pts_recent, min_disp=35.0 * res_scale)

                is_moving = len(st.world_delta_history) >= min_world_samples and target_world_speed >= min_target_motion_vel
                if dist <= lock_radius and is_moving:
                    lock_streak += 1
                else:
                    lock_streak = 0

                st.last_frame_idx = uniq_seq_idx
                st.last_timestamp = rf.timestamp
                st.last_box = box
                st.last_dist = dist
                st.last_rel = (rel_x, rel_y)
                st.last_vel = approach_vel
                st.last_speed_2d = speed_2d
                st.last_accel = accel
                st.last_jerk = jerk
                st.lock_streak = lock_streak

                sample = _TrackSample(
                    seq_idx=uniq_seq_idx,
                    frame_idx=rf.frame_idx,
                    timestamp=rf.timestamp,
                    box=box,
                    dist=dist,
                    rel_x=rel_x,
                    rel_y=rel_y,
                    approach_vel=approach_vel,
                    speed_2d=speed_2d,
                    accel=accel,
                    jerk=jerk,
                    linearity=linearity,
                    lock_frames=lock_streak,
                    target_world_speed=target_world_speed,
                )
                track_series.setdefault(tid, {})[uniq_seq_idx] = sample
                frame_samples[tid] = sample
                candidates.append((box, st))

            chosen = _select_active_target(
                candidates=candidates,
                head_classes=effective_head_ids,
                crosshair=crosshair,
                prev_track_id=prev_active_tid,
            )

            if chosen is None:
                prev_active_tid = None
                telemetry.append(
                    FrameTelemetry(
                        frame_idx=rf.frame_idx,
                        timestamp=rf.timestamp,
                        boxes=display_boxes,
                        active_target=None,
                        crosshair=crosshair,
                        distance_px=None,
                        approach_vel_px_s=0.0,
                        speed_px_s=0.0,
                        accel_px_s2=0.0,
                        jerk_px_s3=0.0,
                        linearity_ratio=None,
                        lock_frames=0,
                    )
                )
                continue

            active_box, _ = chosen
            prev_active_tid = active_box.track_id
            smp = frame_samples[active_box.track_id]

            telemetry.append(
                FrameTelemetry(
                    frame_idx=rf.frame_idx,
                    timestamp=rf.timestamp,
                    boxes=display_boxes,
                    active_target=active_box,
                    crosshair=crosshair,
                    distance_px=smp.dist,
                    approach_vel_px_s=smp.approach_vel,
                    speed_px_s=smp.speed_2d,
                    accel_px_s2=smp.accel,
                    jerk_px_s3=smp.jerk,
                    linearity_ratio=smp.linearity,
                    lock_frames=smp.lock_frames,
                    target_world_speed_px_s=smp.target_world_speed,
                )
            )

        events = KinematicAnalyzer._classify_anomalies(
            telemetry=telemetry,
            track_series=track_series,
            fps=eff_fps,
            res_scale=res_scale,
            snap_dist_thresh=snap_dist_thresh,
            snap_vel_thresh=snap_vel_thresh,
            snap_hit_radius=snap_hit_radius,
            lock_radius=lock_radius,
            min_lock_frames=min_lock_frames,
            linearity_thresh=linearity_thresh,
        )

        # Preserve reviewer Confirm / False Positive / Note across threshold re-scoring
        if previous_events:
            KinematicAnalyzer._carry_over_reviews(events, previous_events)

        # Tag frames covered by events so viewport HUD can display active alerts (supports subclip offsets)
        frame_idx_to_pos = {ft.frame_idx: pos for pos, ft in enumerate(telemetry)}
        for ev in events:
            if ev.status == "false_positive":
                continue
            for vf_i in range(ev.start_frame, ev.end_frame + 1):
                pos = frame_idx_to_pos.get(vf_i)
                if pos is None:
                    continue
                cur_sev = telemetry[pos].active_severity
                if cur_sev is None or SEVERITY_ORDER[ev.severity] > SEVERITY_ORDER.get(cur_sev, 0):
                    telemetry[pos].active_severity = ev.severity
                    telemetry[pos].active_label = ev.label

        risk_score = compute_clip_risk_score(events, duration_sec)
        return AnalysisResult(
            video_path=video_path,
            model_path=model_path,
            width=width,
            height=height,
            fps=fps,
            duration_sec=duration_sec,
            crosshair=crosshair,
            yolo_conf=config.yolo_conf,
            available_classes=avail_cls,
            raw_frames=raw_frames,
            frames=telemetry,
            events=events,
            risk_score=risk_score,
            duplicate_frames=dup_count,
        )

    @staticmethod
    def _track_has_overshoot(
        series: dict[int, _TrackSample],
        start_seq: int,
        hit_seq: int,
        res_scale: float,
        fps_scale: float = 1.0,
    ) -> bool:
        """Check whether the crosshair crossed past ``track_id``'s center after ``hit_seq``."""
        s_start = series.get(start_seq)
        s_hit = series.get(hit_seq)
        if s_start is None or s_hit is None:
            return False

        norm = math.hypot(s_start.rel_x, s_start.rel_y)
        if norm < 1e-4:
            return False
        ux, uy = s_start.rel_x / norm, s_start.rel_y / norm

        check_frames = max(4, int(round(5 * fps_scale)))
        for k in range(hit_seq, hit_seq + check_frames):
            sk = series.get(k)
            if sk is None:
                break
            proj = sk.rel_x * ux + sk.rel_y * uy
            if proj < -4.5 * res_scale:
                return True
        return False

    @staticmethod
    def _classify_anomalies(
        telemetry: list[FrameTelemetry],
        track_series: dict[int, dict[int, _TrackSample]],
        fps: float,
        res_scale: float,
        snap_dist_thresh: float,
        snap_vel_thresh: float,
        snap_hit_radius: float,
        lock_radius: float,
        min_lock_frames: int,
        linearity_thresh: float,
    ) -> list[FlaggedEvent]:
        n = len(telemetry)
        raw_events: list[FlaggedEvent] = []
        if n < 3:
            return raw_events

        fps_scale = max(0.4, fps / 60.0)
        stop_speed_ceil = 95.0 * res_scale
        short_lock_min = max(4, min_lock_frames // 2)
        max_snap_lookback = max(2, int(round(2 * fps_scale)))
        stop_win_frames = max(3, int(round(5 * fps_scale)))
        max_lin_bout = max(8, int(round(16 * fps_scale)))
        min_lin_bout = max(3, int(round(4 * fps_scale)))
        min_step_px = max(0.5, (2.2 * res_scale) / fps_scale)
        acq_win_frames = max(2, int(round(4 * fps_scale)))

        for tid, series in track_series.items():
            seq_indices = sorted(series.keys())
            if len(seq_indices) < 3:
                continue

            # --------------------------------------------------------------
            # 1. RED: hard_snap (gap > min_snap_dist_px closed into hitbox center in ~16-33 ms, zero overshoot)
            # --------------------------------------------------------------
            # Allow slight 6.5 px tolerance for YouTube/Twitch H.264/VP9 macroblock quantization on huge snaps
            compressed_hit_radius = max(snap_hit_radius, 6.5 * res_scale)
            for i in seq_indices:
                si = series[i]
                if si.dist > compressed_hit_radius:
                    continue
                for lookback in range(1, max_snap_lookback + 1):
                    j = i - lookback
                    sj = series.get(j)
                    if sj is None:
                        continue
                    gap_closed = sj.dist - si.dist
                    req_dist = snap_dist_thresh if si.dist <= snap_hit_radius else snap_dist_thresh * 1.25
                    vels = [series[k].approach_vel for k in range(j + 1, i + 1) if k in series]
                    peak_vel = max(vels, default=0.0)
                    if gap_closed >= req_dist and peak_vel >= snap_vel_thresh * 0.85:
                        if not KinematicAnalyzer._track_has_overshoot(series, j, i, res_scale, fps_scale):
                            raw_events.append(
                                FlaggedEvent(
                                    event_id=f"red_snap_{tid}_{si.frame_idx}",
                                    severity=SEVERITY_RED,
                                    anomaly_type="hard_snap",
                                    label="HARD SNAP",
                                    timestamp=si.timestamp,
                                    start_frame=sj.frame_idx,
                                    peak_frame=si.frame_idx,
                                    end_frame=min(telemetry[-1].frame_idx, si.frame_idx + max_snap_lookback),
                                    track_id=tid,
                                    key_metric=f"{gap_closed / res_scale:.0f}px in {lookback}f ({peak_vel / res_scale:.0f} px/s)",
                                    metrics={
                                        "gap_closed_px": gap_closed / res_scale,
                                        "final_dist_px": si.dist / res_scale,
                                        "peak_vel_px_s": peak_vel / res_scale,
                                        "frames": float(lookback),
                                    },
                                )
                            )
                            break

            # --------------------------------------------------------------
            # 2. RED: zero_jerk_stop (instant brake from peak flick speed to ~0 on hitbox entry)
            # --------------------------------------------------------------
            for i in seq_indices:
                si = series[i]
                s_prev = series.get(i - 1)
                s_next = series.get(i + 1)
                if s_prev is None or s_next is None:
                    continue

                hitbox_r = min(
                    26.0 * res_scale,
                    max(lock_radius * 1.35, 0.42 * min(si.box.width, si.box.height)),
                )
                win_keys = [k for k in range(i - stop_win_frames, i + 1) if k in series]
                if len(win_keys) < 2:
                    continue
                win_start = win_keys[0]
                peak_vel = max(series[k].approach_vel for k in win_keys)
                start_dist = max(series[k].dist for k in win_keys[:-1])
                post_speed = s_next.speed_2d
                decel_mag = abs(min(si.accel, s_next.accel))

                if (
                    si.dist <= hitbox_r
                    and peak_vel >= snap_vel_thresh
                    and (start_dist - si.dist) >= snap_dist_thresh * 0.75
                    and post_speed <= stop_speed_ceil
                    and decel_mag >= snap_vel_thresh * fps * 0.45
                    and not KinematicAnalyzer._track_has_overshoot(series, win_start, i, res_scale, fps_scale)
                ):
                    raw_events.append(
                        FlaggedEvent(
                            event_id=f"red_stop_{tid}_{si.frame_idx}",
                            severity=SEVERITY_RED,
                            anomaly_type="zero_jerk_stop",
                            label="ZERO-JERK STOP",
                            timestamp=si.timestamp,
                            start_frame=series[win_start].frame_idx,
                            peak_frame=si.frame_idx,
                            end_frame=s_next.frame_idx,
                            track_id=tid,
                            key_metric=f"{peak_vel / res_scale:.0f}->{post_speed / res_scale:.0f} px/s",
                            metrics={
                                "peak_vel_px_s": peak_vel / res_scale,
                                "post_speed_px_s": post_speed / res_scale,
                                "decel_px_s2": decel_mag / res_scale,
                                "jerk_px_s3": abs(s_next.jerk) / res_scale,
                            },
                        )
                    )

            # --------------------------------------------------------------
            # 3. ORANGE: pixel_lock (glued within lock_radius_px for >= min_lock_frames on moving target)
            # --------------------------------------------------------------
            pos = 0
            while pos < len(seq_indices):
                cur_seq = seq_indices[pos]
                if series[cur_seq].lock_frames >= min_lock_frames:
                    end_pos = pos
                    while (
                        end_pos + 1 < len(seq_indices)
                        and seq_indices[end_pos + 1] == seq_indices[end_pos] + 1
                        and series[seq_indices[end_pos + 1]].lock_frames > series[seq_indices[end_pos]].lock_frames
                    ):
                        end_pos += 1
                    end_seq = seq_indices[end_pos]
                    total_lock = series[end_seq].lock_frames
                    start_seq = max(seq_indices[0], end_seq - total_lock + 1)
                    s_start = series.get(start_seq, series[cur_seq])
                    s_mid = series.get((start_seq + end_seq) // 2, series[end_seq])
                    dists = [series[k].dist / res_scale for k in range(start_seq, end_seq + 1) if k in series]
                    mean_dist = float(np.mean(dists)) if dists else 0.0
                    raw_events.append(
                        FlaggedEvent(
                            event_id=f"ora_lock_{tid}_{s_start.frame_idx}",
                            severity=SEVERITY_ORANGE,
                            anomaly_type="pixel_lock",
                            label="PIXEL LOCK",
                            timestamp=s_start.timestamp,
                            start_frame=s_start.frame_idx,
                            peak_frame=s_mid.frame_idx,
                            end_frame=series[end_seq].frame_idx,
                            track_id=tid,
                            key_metric=f"{total_lock} fr @ {mean_dist:.1f} px",
                            metrics={
                                "lock_frames": float(total_lock),
                                "lock_duration_ms": (total_lock / fps) * 1000.0,
                                "mean_dist_px": mean_dist,
                            },
                        )
                    )
                    pos = end_pos + 1
                else:
                    pos += 1

            # --------------------------------------------------------------
            # 4. ORANGE: linear_path (full-bout high-speed flick with robotic linearity >= thresh)
            # --------------------------------------------------------------
            for i in seq_indices:
                si = series[i]
                if si.dist > lock_radius * 2.4:
                    continue
                # Must be the arrival frame of an active approach (not sitting still after arrival)
                if si.speed_2d < 140.0 * res_scale:
                    continue

                # Walk backward to find the true onset of this contiguous flick bout (~267 ms max)
                s_i = i
                while (s_i - 1) in series and (i - (s_i - 1)) <= max_lin_bout:
                    prev_s = series[s_i - 1]
                    cur_s = series[s_i]
                    step_px = math.hypot(cur_s.rel_x - prev_s.rel_x, cur_s.rel_y - prev_s.rel_y)
                    if step_px < min_step_px:
                        break
                    s_i -= 1

                bout_len = i - s_i
                if bout_len < min_lin_bout:
                    continue

                pts = [(-series[k].rel_x, -series[k].rel_y) for k in range(s_i, i + 1)]
                lin = _compute_path_linearity(pts, min_disp=snap_dist_thresh * 0.75)
                if lin is None:
                    continue
                bout_vel = max(series[k].speed_2d for k in range(s_i + 1, i + 1))
                bout_disp = series[s_i].dist - si.dist

                # Compensate for coarse polygonal chord sampling when a flick spans <= 6 frames
                eff_lin_thresh = min(0.995, linearity_thresh + 0.012) if bout_len <= 6 else linearity_thresh

                if (
                    lin >= eff_lin_thresh
                    and bout_vel >= snap_vel_thresh * 0.55
                    and bout_disp >= snap_dist_thresh * 0.70
                ):
                    raw_events.append(
                        FlaggedEvent(
                            event_id=f"ora_lin_{tid}_{si.frame_idx}",
                            severity=SEVERITY_ORANGE,
                            anomaly_type="linear_path",
                            label="LINEAR PATH",
                            timestamp=si.timestamp,
                            start_frame=series[s_i].frame_idx,
                            peak_frame=si.frame_idx,
                            end_frame=si.frame_idx,
                            track_id=tid,
                            key_metric=f"Lin {lin:.3f} ({bout_vel / res_scale:.0f} px/s)",
                            metrics={
                                "linearity_ratio": lin,
                                "peak_vel_px_s": bout_vel / res_scale,
                                "disp_px": bout_disp / res_scale,
                            },
                        )
                    )

            # --------------------------------------------------------------
            # 5. YELLOW: fast_acquisition (borderline fast flick or short lock needing human review)
            # --------------------------------------------------------------
            for i in seq_indices:
                si = series[i]
                if si.dist <= lock_radius * 2.2 and (i - acq_win_frames) in series:
                    s_i = i - acq_win_frames
                    disp = series[s_i].dist - si.dist
                    p_vel = max(series[k].approach_vel for k in range(s_i + 1, i + 1) if k in series)
                    if disp >= snap_dist_thresh * 0.55 and p_vel >= snap_vel_thresh * 0.50:
                        raw_events.append(
                            FlaggedEvent(
                                event_id=f"yel_acq_{tid}_{si.frame_idx}",
                                severity=SEVERITY_YELLOW,
                                anomaly_type="fast_acquisition",
                                label="FAST ACQUISITION",
                                timestamp=si.timestamp,
                                start_frame=series[s_i].frame_idx,
                                peak_frame=si.frame_idx,
                                end_frame=si.frame_idx,
                                track_id=tid,
                                key_metric=f"{p_vel / res_scale:.0f} px/s ({disp / res_scale:.0f} px)",
                                metrics={
                                    "peak_vel_px_s": p_vel / res_scale,
                                    "disp_px": disp / res_scale,
                                },
                            )
                        )
                        continue

                next_lock = series[i + 1].lock_frames if (i + 1) in series else 0
                if short_lock_min <= si.lock_frames < min_lock_frames and next_lock == 0:
                    s_seq = max(seq_indices[0], i - si.lock_frames + 1)
                    s_start = series.get(s_seq, si)
                    raw_events.append(
                        FlaggedEvent(
                            event_id=f"yel_lock_{tid}_{s_start.frame_idx}",
                            severity=SEVERITY_YELLOW,
                            anomaly_type="fast_acquisition",
                            label="SHORT LOCK",
                            timestamp=s_start.timestamp,
                            start_frame=s_start.frame_idx,
                            peak_frame=si.frame_idx,
                            end_frame=si.frame_idx,
                            track_id=tid,
                            key_metric=f"{si.lock_frames} fr lock",
                            metrics={"lock_frames": float(si.lock_frames)},
                        )
                    )

        return KinematicAnalyzer._deduplicate_events(raw_events, min_gap_sec=0.35)

    @staticmethod
    def _deduplicate_events(events: list[FlaggedEvent], min_gap_sec: float = 0.35) -> list[FlaggedEvent]:
        """Suppress overlapping duplicate triggers, keeping higher-severity and higher-peak events."""
        if not events:
            return []

        # Sort by severity descending, then peak velocity / lock metric descending
        def priority_key(ev: FlaggedEvent) -> tuple[int, float]:
            primary_metric = max(ev.metrics.values(), default=0.0)
            return (SEVERITY_ORDER.get(ev.severity, 0), primary_metric)

        ordered = sorted(events, key=priority_key, reverse=True)
        accepted: list[FlaggedEvent] = []

        for cand in ordered:
            conflict = False
            for kept in accepted:
                # Same anomaly type within min_gap_sec, or lower-tier YELLOW overlapping RED/ORANGE
                time_diff = abs(cand.timestamp - kept.timestamp)
                frames_overlap = not (cand.end_frame < kept.start_frame - 2 or cand.start_frame > kept.end_frame + 2)
                if cand.anomaly_type == kept.anomaly_type and (time_diff < min_gap_sec or frames_overlap):
                    conflict = True
                    break
                if cand.severity == SEVERITY_YELLOW and kept.severity in (SEVERITY_RED, SEVERITY_ORANGE):
                    if time_diff < 0.45 or frames_overlap:
                        conflict = True
                        break
            if not conflict:
                accepted.append(cand)

        accepted.sort(key=lambda e: (e.timestamp, -SEVERITY_ORDER.get(e.severity, 0)))
        return accepted

    @staticmethod
    def _carry_over_reviews(new_events: list[FlaggedEvent], old_events: list[FlaggedEvent]) -> None:
        """Preserve reviewer status/notes when re-scoring cached frames with adjusted sliders."""
        for nev in new_events:
            for oev in old_events:
                if nev.anomaly_type == oev.anomaly_type and abs(nev.timestamp - oev.timestamp) <= 0.25:
                    nev.status = oev.status
                    nev.note = oev.note
                    break


# ---------------------------------------------------------------------------
# Sidecar Telemetry Cache Persistence
# ---------------------------------------------------------------------------


def sidecar_cache_path(video_path: str | Path) -> Path:
    """Return path in ``~/.clipguard/cache/`` keyed by video path + mtime + size."""
    vp = Path(video_path).resolve()
    stat = vp.stat() if vp.exists() else None
    sig = f"{vp}|{stat.st_size if stat else 0}|{stat.st_mtime_ns if stat else 0}"
    digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:16]
    cache_dir = Path.home() / ".clipguard" / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir / f"{vp.stem}_{digest}.json"


def save_inference_cache(result: AnalysisResult) -> Path | None:
    """Persist raw YOLO + ByteTrack frame detections and reviewer notes to JSON sidecar cache.

    If an existing cache for the same model and confidence covers a broader frame span
    than ``result`` (e.g., saving a trimmed sub-clip after scanning the full video),
    merges the updated frame range into the existing cache rather than truncating it.
    """
    if not result.video_path or not Path(result.video_path).exists():
        return None
    try:
        cpath = sidecar_cache_path(result.video_path)
        merged_raw_dicts = [rf.to_dict() for rf in result.raw_frames]
        merged_event_dicts = [ev.to_dict() for ev in result.events]
        merged_classes = {str(k): v for k, v in result.available_classes.items()}

        if cpath.exists() and result.raw_frames:
            try:
                old_data = json.loads(cpath.read_text(encoding="utf-8"))
                old_model = Path(old_data.get("model_path", "")).resolve() if old_data.get("model_path") else None
                new_model = Path(result.model_path).resolve() if result.model_path else None
                same_model_conf = (
                    old_model == new_model
                    and abs(float(old_data.get("yolo_conf", -1.0)) - float(result.yolo_conf)) <= 1e-3
                )
                if same_model_conf:
                    old_raw_list = old_data.get("raw_frames") or []
                    if len(old_raw_list) > len(merged_raw_dicts):
                        by_idx: dict[int, dict[str, Any]] = {int(r["frame_idx"]): r for r in old_raw_list}
                        for r in merged_raw_dicts:
                            by_idx[int(r["frame_idx"])] = r
                        merged_raw_dicts = [by_idx[k] for k in sorted(by_idx.keys())]

                        sub_s = result.raw_frames[0].frame_idx
                        sub_e = result.raw_frames[-1].frame_idx
                        kept_old_evs = [
                            e
                            for e in (old_data.get("events") or [])
                            if int(e.get("peak_frame", -1)) < sub_s or int(e.get("peak_frame", -1)) > sub_e
                        ]
                        merged_event_dicts = kept_old_evs + merged_event_dicts
                        merged_event_dicts.sort(key=lambda e: float(e.get("timestamp", 0.0)))
                        for k_cls, v_cls in (old_data.get("available_classes") or {}).items():
                            merged_classes.setdefault(str(k_cls), str(v_cls))
            except Exception:
                pass

        payload = {
            "video_path": result.video_path,
            "model_path": result.model_path,
            "width": result.width,
            "height": result.height,
            "fps": result.fps,
            "yolo_conf": result.yolo_conf,
            "available_classes": merged_classes,
            "raw_frames": merged_raw_dicts,
            "events": merged_event_dicts,
        }
        cpath.write_text(json.dumps(payload), encoding="utf-8")
        return cpath
    except Exception as exc:
        logger.warning("Could not write inference cache: %s", exc)
        return None


def load_inference_cache(
    video_path: str | Path,
    model_path: str,
    yolo_conf: float,
    frame_range: tuple[int, int] | None = None,
) -> dict[str, Any] | None:
    """Load cached raw frame detections if video, model, confidence, and requested frame window match."""
    vp = Path(video_path)
    if not vp.exists():
        return None
    cpath = sidecar_cache_path(vp)
    if not cpath.exists():
        return None
    try:
        data = json.loads(cpath.read_text(encoding="utf-8"))
        cached_model = Path(data.get("model_path", "")).resolve() if data.get("model_path") else None
        req_model = Path(model_path).resolve() if model_path else None
        if cached_model != req_model:
            return None
        if abs(float(data.get("yolo_conf", -1.0)) - float(yolo_conf)) > 1e-3:
            return None

        raw_frames = [RawFrameInference.from_dict(r) for r in data.get("raw_frames", [])]
        if not raw_frames:
            return None

        c_start = raw_frames[0].frame_idx
        c_end = raw_frames[-1].frame_idx
        if frame_range is not None:
            req_s, req_e = frame_range
            # Allow instant subset slicing if cached range fully covers requested [req_s, req_e]
            if req_s < c_start or req_e > c_end:
                return None
            raw_frames = [rf for rf in raw_frames if req_s <= rf.frame_idx <= req_e]
            if not raw_frames:
                return None
        elif c_start > 0:
            # Full video requested, but cache only holds a partial subclip
            return None

        events = [FlaggedEvent.from_dict(e) for e in data.get("events", [])]
        if frame_range is not None:
            req_s, req_e = frame_range
            events = [e for e in events if req_s <= e.peak_frame <= req_e]

        return {
            "available_classes": {int(k): str(v) for k, v in (data.get("available_classes") or {}).items()},
            "raw_frames": raw_frames,
            "events": events,
        }
    except Exception as exc:
        logger.warning("Ignoring invalid inference cache %s: %s", cpath, exc)
        return None


# ---------------------------------------------------------------------------
# Built-In Synthetic Demo & Self-Test Helper
# ---------------------------------------------------------------------------


def generate_synthetic_telemetry(
    width: int = 1920,
    height: int = 1080,
    fps: float = 60.0,
    duration_sec: float = 12.0,
    mode: str = "anomalous",
) -> list[RawFrameInference]:
    """Generate deterministic synthetic FPS frame detections for verification and demo mode.

    Parameters
    ----------
    mode:
        ``"anomalous"`` creates a 12-second sequence showcasing:
          - t=1.2s: Natural curved human flick with slight overshoot (unflagged)
          - t=3.8s: Blatant 1-frame RED ``hard_snap`` + ``zero_jerk_stop`` (175px -> 1.5px)
          - t=6.0s: 26-frame ORANGE ``pixel_lock`` tracking a strafing enemy within ~2px
          - t=8.6s: 7-frame robotic dead-straight ORANGE ``linear_path`` flick
          - t=10.5s: Borderline fast flick YELLOW ``fast_acquisition``
        ``"legit"`` creates a 12-second sequence of curved human flicks with organic
        bell-shaped velocity profiles and natural micro-overshoot.
    """
    rng = np.random.default_rng(42)
    total_frames = int(round(fps * duration_sec))
    ch_x, ch_y = width / 2.0, height / 2.0
    rs = max(0.35, math.hypot(width, height) / REF_DIAG_1080P)
    fs = max(0.4, fps / 60.0)
    frames: list[RawFrameInference] = []

    def make_head_and_body(track_id: int, hx: float, hy: float) -> list[DetectedBox]:
        hr = 14.0 * rs
        bw = 34.0 * rs
        head_box = DetectedBox(
            track_id=track_id,
            class_id=7,
            class_name="head",
            conf=0.88,
            bbox=(hx - hr, hy - hr, hx + hr, hy + hr),
            center=(hx, hy),
        )
        body_box = DetectedBox(
            track_id=track_id + 100,
            class_id=0,
            class_name="player",
            conf=0.92,
            bbox=(hx - bw, hy - 16.0 * rs, hx + bw, hy + 110.0 * rs),
            center=(hx, hy + 47.0 * rs),
        )
        return [head_box, body_box]

    for f in range(total_frames):
        t = f / fps
        cam_dx, cam_dy = 0.0, 0.0
        boxes: list[DetectedBox] = []

        if mode == "legit":
            # Two organic curved flicks with minimum-jerk S-curve + curved Y-arc + slight overshoot
            if 1.5 <= t <= 3.0:
                u = min(1.0, max(0.0, (t - 1.7) / 0.22))
                s = 10 * u**3 - 15 * u**4 + 6 * u**5
                overshoot = (12.0 * rs) * math.sin(math.pi * u) if u < 1.0 else 0.0
                arc_y = (26.0 * rs) * math.sin(math.pi * u)
                # After arrival (u >= 1), natural human drift ~12 px rather than dead-center lock
                post_drift_x = (11.0 * rs) * math.cos((t - 1.92) * 5.5) if t > 1.92 else 0.0
                post_drift_y = (8.0 * rs) * math.sin((t - 1.92) * 4.5) if t > 1.92 else 0.0
                tx = ch_x + (165.0 * rs) * (1.0 - s) - overshoot + post_drift_x + rng.normal(0, 1.4 * rs)
                ty = ch_y - (35.0 * rs) * (1.0 - s) + arc_y + post_drift_y + rng.normal(0, 1.4 * rs)
                if 1.7 <= t <= 1.95:
                    cam_dx = (12.0 * rs) / fs
                boxes = make_head_and_body(1, tx, ty)
            elif 6.0 <= t <= 8.0:
                # Loose human tracking (~16 px offset wandering organically)
                phase = (t - 6.0) * 4.5
                tx = ch_x + (16.0 * rs) * math.sin(phase) + rng.normal(0, 1.8 * rs)
                ty = ch_y + (11.0 * rs) * math.cos(phase * 1.3) + rng.normal(0, 1.6 * rs)
                cam_dx = ((4.5 * rs) * math.cos(phase)) / fs
                boxes = make_head_and_body(2, tx, ty)

        else:
            # --- Event 0 (1.0s - 2.2s): Natural human curved flick (control) ---
            if 1.0 <= t <= 2.2:
                if t < 1.25:
                    tx, ty = ch_x - 150.0 * rs, ch_y + 40.0 * rs
                elif t <= 1.48:
                    u = (t - 1.25) / 0.23
                    s = 10 * u**3 - 15 * u**4 + 6 * u**5
                    arc = (28.0 * rs) * math.sin(math.pi * u)
                    tx = ch_x - (150.0 * rs) * (1.0 - s) + (9.0 * rs) * math.sin(math.pi * u)
                    ty = ch_y + (40.0 * rs) * (1.0 - s) - arc
                    cam_dx = (-11.0 * rs) / fs
                else:
                    tx = ch_x + (11.0 * rs) * math.cos((t - 1.48) * 7.0)
                    ty = ch_y + (8.0 * rs) * math.sin((t - 1.48) * 5.0)
                boxes = make_head_and_body(1, tx, ty)

            # --- Event 1 (3.3s - 4.5s): RED hard_snap + zero_jerk_stop ---
            elif 3.3 <= t <= 4.5:
                snap_frame = int(round(3.80 * fps))
                if f < snap_frame:
                    tx, ty = ch_x + 185.0 * rs, ch_y - 48.0 * rs
                elif f == snap_frame:
                    tx, ty = ch_x + 1.1 * rs, ch_y - 0.5 * rs
                    cam_dx, cam_dy = 184.0 * rs, -47.5 * rs
                else:
                    tx, ty = ch_x + 1.0 * rs, ch_y - 0.4 * rs
                boxes = make_head_and_body(2, tx, ty)

            # --- Event 2 (5.7s - 6.7s): ORANGE pixel_lock on fast-strafing target ---
            elif 5.7 <= t <= 6.7:
                if t < 5.95:
                    tx = ch_x + (42.0 * rs) * (1.0 - (t - 5.7) / 0.25)
                    ty = ch_y + 6.0 * rs
                elif t <= 6.42:
                    tx = ch_x + (1.4 * rs) * math.sin((t - 5.95) * 18.0)
                    ty = ch_y + (0.9 * rs) * math.cos((t - 5.95) * 14.0)
                    cam_dx = (9.5 * rs) / fs
                    cam_dy = (-1.2 * rs) / fs
                else:
                    tx = ch_x + 22.0 * rs
                    ty = ch_y + 10.0 * rs
                boxes = make_head_and_body(3, tx, ty)

            # --- Event 3 (8.2s - 9.2s): ORANGE linear_path (~117 ms dead-straight robotic ramp) ---
            elif 8.2 <= t <= 9.2:
                s_f = int(round(8.55 * fps))
                ramp_frames = max(4, int(round(7 * fs)))
                e_f = s_f + ramp_frames
                if f < s_f:
                    tx, ty = ch_x - 168.0 * rs, ch_y - 96.0 * rs
                elif f <= e_f:
                    alpha = (f - s_f) / float(ramp_frames)
                    tx = ch_x - (168.0 * rs) * (1.0 - alpha) + (6.0 * rs) * alpha
                    ty = ch_y - (96.0 * rs) * (1.0 - alpha) + (3.42857 * rs) * alpha
                    cam_dx, cam_dy = (-24.0 * rs) / fs, (-13.7 * rs) / fs
                else:
                    drift = ((f - e_f) / fs) * (3.2 * rs)
                    tx = ch_x + 6.0 * rs + min(24.0 * rs, drift)
                    ty = ch_y + 3.4 * rs + min(14.0 * rs, drift * 0.6)
                boxes = make_head_and_body(4, tx, ty)

            # --- Event 4 (10.2s - 11.2s): YELLOW fast_acquisition (curved fast flick) ---
            elif 10.2 <= t <= 11.2:
                s_f = int(round(10.50 * fps))
                acq_frames = max(3, int(round(4 * fs)))
                e_f = s_f + acq_frames
                if f < s_f:
                    tx, ty = ch_x + 92.0 * rs, ch_y + 30.0 * rs
                elif f <= e_f:
                    u = (f - s_f) / float(acq_frames)
                    arc = (18.0 * rs) * math.sin(math.pi * u)
                    tx = ch_x + (92.0 * rs) * (1.0 - u) - (8.0 * rs) * u
                    ty = ch_y + (30.0 * rs) * (1.0 - u) + arc
                    cam_dx = (22.0 * rs) / fs
                else:
                    tx = ch_x - 14.0 * rs
                    ty = ch_y + 9.0 * rs
                boxes = make_head_and_body(5, tx, ty)

        frames.append(
            RawFrameInference(
                frame_idx=f,
                timestamp=t,
                boxes=boxes,
                camera_delta=(cam_dx, cam_dy),
            )
        )

    return frames


def run_self_test() -> dict[str, Any]:
    """Execute built-in kinematic and anomaly-classification verification on synthetic clips.

    Raises ``AssertionError`` if any expected invariant fails.
    """
    cfg = AppConfig()
    cfg.apply_preset("Balanced")
    cfg.class_mapping = ClassMapping(head=[7], body=[], enemy=[0, 1])

    avail = {0: "player", 7: "head"}

    # 1. Verify anomalous clip detects RED, ORANGE, YELLOW and scores high risk
    anom_raw = generate_synthetic_telemetry(mode="anomalous")
    anom_res = KinematicAnalyzer.analyze(
        raw_frames=anom_raw,
        width=1920,
        height=1080,
        fps=60.0,
        config=cfg,
        video_path="<synthetic_anomalous>",
        model_path="<synthetic_sunxds>",
        available_classes=avail,
    )
    anom_counts = anom_res.counts_by_severity()
    detected_types = {ev.anomaly_type for ev in anom_res.events}

    assert anom_counts[SEVERITY_RED] >= 1, f"Expected >=1 RED flag, got {anom_counts}"
    assert anom_counts[SEVERITY_ORANGE] >= 2, f"Expected >=2 ORANGE flags, got {anom_counts}"
    assert "hard_snap" in detected_types or "zero_jerk_stop" in detected_types, (
        f"Expected hard_snap/zero_jerk_stop in {detected_types}"
    )
    assert "pixel_lock" in detected_types, f"Expected pixel_lock in {detected_types}"
    assert "linear_path" in detected_types, f"Expected linear_path in {detected_types}"
    assert anom_res.risk_score >= 60, f"Expected risk_score >= 60, got {anom_res.risk_score}"

    # 2. Verify legit human control clip produces zero RED/ORANGE anomalies
    legit_raw = generate_synthetic_telemetry(mode="legit")
    legit_res = KinematicAnalyzer.analyze(
        raw_frames=legit_raw,
        width=1920,
        height=1080,
        fps=60.0,
        config=cfg,
        video_path="<synthetic_legit>",
        model_path="<synthetic_sunxds>",
        available_classes=avail,
    )
    legit_counts = legit_res.counts_by_severity()
    assert legit_counts[SEVERITY_RED] == 0, f"Legit clip triggered RED flag: {legit_res.events}"
    assert legit_counts[SEVERITY_ORANGE] == 0, f"Legit clip triggered ORANGE flag: {legit_res.events}"
    assert legit_res.risk_score < 20, f"Expected legit risk_score < 20, got {legit_res.risk_score}"

    # 3. Verify 240 FPS 4K and 30 FPS 720p normalization invariance
    for w_i, h_i, fps_i in ((1280, 720, 30.0), (3840, 2160, 240.0)):
        r_hi = KinematicAnalyzer.analyze(
            generate_synthetic_telemetry(width=w_i, height=h_i, fps=fps_i, mode="anomalous"),
            w_i,
            h_i,
            fps_i,
            cfg,
            available_classes=avail,
        )
        r_lo = KinematicAnalyzer.analyze(
            generate_synthetic_telemetry(width=w_i, height=h_i, fps=fps_i, mode="legit"),
            w_i,
            h_i,
            fps_i,
            cfg,
            available_classes=avail,
        )
        assert r_hi.counts_by_severity()[SEVERITY_RED] >= 1 and r_hi.risk_score >= 60
        assert r_lo.counts_by_severity()[SEVERITY_RED] == 0 and r_lo.counts_by_severity()[SEVERITY_ORANGE] == 0

    # 4. Verify 1-class enemy-only model still catches headshot anomalies via anatomical head anchor
    cfg_body_only = AppConfig()
    cfg_body_only.apply_preset("Balanced")
    cfg_body_only.class_mapping = ClassMapping(head=[], body=[], enemy=[0])
    res_1cls = KinematicAnalyzer.analyze(anom_raw, 1920, 1080, 60.0, cfg_body_only, available_classes={0: "player"})
    assert res_1cls.counts_by_severity()[SEVERITY_RED] >= 1 and res_1cls.risk_score >= 60

    # 5. Verify boundary resilience (0-frame clip & zero-dt duplicate timestamps)
    res_zero = KinematicAnalyzer.analyze([], 1920, 1080, 60.0, cfg)
    assert res_zero.risk_score == 0 and len(res_zero.frames) == 0

    return {
        "status": "PASS",
        "anomalous_risk_score": anom_res.risk_score,
        "anomalous_counts": anom_counts,
        "anomalous_events": [ev.to_dict() for ev in anom_res.events],
        "legit_risk_score": legit_res.risk_score,
        "legit_counts": legit_counts,
    }


if __name__ == "__main__":
    summary = run_self_test()
    print("ClipGuard Kinematic Analyzer Self-Test:", summary["status"])
    print(f"  Anomalous Clip Risk Score : {summary['anomalous_risk_score']}/100  Counts={summary['anomalous_counts']}")
    for ev in summary["anomalous_events"]:
        print(f"    [{ev['severity']:6s}] t={ev['timestamp']:5.2f}s  {ev['label']:18s}  {ev['key_metric']}")
    print(f"  Legit Control Risk Score  : {summary['legit_risk_score']}/100  Counts={summary['legit_counts']}")
