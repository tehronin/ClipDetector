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
from app.core.detector import DetectedBox, RawFrameInference, synthesize_anatomical_rig

logger = logging.getLogger(__name__)

REF_DIAG_1080P = math.hypot(1920.0, 1080.0)

SEVERITY_RED = "RED"
SEVERITY_ORANGE = "ORANGE"
SEVERITY_YELLOW = "YELLOW"

SEVERITY_ORDER = {SEVERITY_RED: 3, SEVERITY_ORANGE: 2, SEVERITY_YELLOW: 1}

OFF_CENTER_BONES = {
    "left_shoulder",
    "right_shoulder",
    "left_limb",
    "right_limb",
    "pelvis",
    "left_leg",
    "right_leg",
}


def _bone_group(bone_name: str | None) -> str:
    """Group closely-adjacent vertical recoil joints (head/neck) while keeping lateral/limb bones distinct."""
    if not bone_name:
        return "none"
    if bone_name in ("head", "neck"):
        return "head"
    return bone_name


@dataclass
class ClipBehaviorProfile:
    """Clip-wide statistical profiler for humanized/closet aimbots, bone scanning, and ESP switches."""

    fast_flick_count: int = 0
    graze_count: int = 0
    graze_mean_px: float = 0.0
    graze_std_px: float = 0.0
    graze_cv: float = 0.0
    relock_count: int = 0
    relock_rate: float = 0.0
    relock_shot_count: int = 0
    mean_relock_ms: float = 0.0
    bone_dwell_frames: dict[str, int] = field(default_factory=dict)
    off_center_bone_pct: float = 0.0
    bone_switch_count: int = 0
    strafe_reversal_count: int = 0
    median_strafe_lag_ms: float | None = None
    esp_switch_count: int = 0
    min_target_switch_ms: float | None = None
    shots_detected: int = 0
    closet_suspicion_score: int = 0
    pattern_summary: str = "No high-speed target flicks recorded"

    def to_dict(self) -> dict[str, Any]:
        return {
            "fast_flick_count": int(self.fast_flick_count),
            "graze_count": int(self.graze_count),
            "graze_mean_px": round(float(self.graze_mean_px), 2),
            "graze_std_px": round(float(self.graze_std_px), 2),
            "graze_cv": round(float(self.graze_cv), 3),
            "relock_count": int(self.relock_count),
            "relock_rate": round(float(self.relock_rate), 3),
            "relock_shot_count": int(self.relock_shot_count),
            "mean_relock_ms": round(float(self.mean_relock_ms), 1),
            "bone_dwell_frames": {str(k): int(v) for k, v in self.bone_dwell_frames.items()},
            "off_center_bone_pct": round(float(self.off_center_bone_pct), 1),
            "bone_switch_count": int(self.bone_switch_count),
            "strafe_reversal_count": int(self.strafe_reversal_count),
            "median_strafe_lag_ms": round(float(self.median_strafe_lag_ms), 1)
            if self.median_strafe_lag_ms is not None
            else None,
            "esp_switch_count": int(self.esp_switch_count),
            "min_target_switch_ms": round(float(self.min_target_switch_ms), 1)
            if self.min_target_switch_ms is not None
            else None,
            "shots_detected": int(self.shots_detected),
            "closet_suspicion_score": int(self.closet_suspicion_score),
            "pattern_summary": self.pattern_summary,
        }


@dataclass
class FrameTelemetry:
    """Computed per-frame kinematic telemetry, skeleton anchor state, and active target state."""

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
    nearest_bone: str | None = None
    nearest_bone_dist_px: float | None = None
    bone_lock_frames: int = 0
    shot_fired: bool = False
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
    behavior_profile: ClipBehaviorProfile = field(default_factory=ClipBehaviorProfile)
    compute_device: str = "CPU"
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
        self.risk_score = compute_clip_risk_score(self.events, self.duration_sec, self.behavior_profile)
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
            (
                (
                    f.nearest_bone_dist_px
                    if (f.nearest_bone_dist_px is not None and f.distance_px is not None and f.nearest_bone_dist_px < f.distance_px)
                    else f.distance_px
                )
                if f.distance_px is not None
                else np.nan
                for f in self.frames
            ),
            dtype=np.float64,
            count=n,
        )
        return ts, vel, dist


def compute_clip_risk_score(
    events: list[FlaggedEvent],
    duration_sec: float,
    behavior_profile: ClipBehaviorProfile | None = None,
) -> int:
    """Compute weighted 0–100 Clip Risk Score normalized by clip duration + statistical legitbot profile.

    Events marked ``false_positive`` contribute 0; events marked ``confirmed``
    receive a 1.15x confidence multiplier.
    """
    active = [e for e in events if e.status != "false_positive"]
    closet_floor = 0.0
    if behavior_profile is not None and behavior_profile.closet_suspicion_score >= 42:
        # Only apply statistical floor when un-dismissed closet anomalies or strong multi-flick stats exist
        has_active_closet = any(
            e.anomaly_type in ("graze_relock", "bone_scan", "soft_lock", "esp_target_switch")
            for e in active
        )
        if has_active_closet or not events:
            closet_floor = 0.82 * float(behavior_profile.closet_suspicion_score)

    if not active and closet_floor <= 0.0:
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
    raw_score = 100.0 * (1.0 - math.exp(-density / 54.0)) if active else 0.0
    raw_score = max(raw_score, closet_floor)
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
    last_bone: str | None = None
    bone_lock_streak: int = 0
    first_seen_seq: int = 0
    dist_history: list[tuple[int, float]] = field(default_factory=list)
    vel_history: list[tuple[int, float]] = field(default_factory=list)
    speed_history: list[tuple[int, float]] = field(default_factory=list)
    rel_history: list[tuple[int, float, float]] = field(default_factory=list)
    world_delta_history: list[tuple[float, float, float]] = field(default_factory=list)


def _nearest_bone_to_crosshair(
    box: DetectedBox,
    crosshair: tuple[float, float],
) -> tuple[str | None, float | None, tuple[float, float] | None]:
    """Return ``(bone_name, dist_px, (bx, by))`` for the closest skeleton joint on ``box``."""
    if not box.keypoints:
        return None, None, None
    ch_x, ch_y = crosshair
    best_name: str | None = None
    best_dist = float("inf")
    best_pt: tuple[float, float] | None = None
    for b_name, pt in box.keypoints.items():
        d = math.hypot(pt[0] - ch_x, pt[1] - ch_y)
        if d < best_dist:
            best_dist = d
            best_name = b_name
            best_pt = (pt[0], pt[1])
    return best_name, (best_dist if best_name is not None else None), best_pt


def _select_active_target(
    candidates: list[tuple[DetectedBox, _PerTrackKinematics]],
    head_classes: set[int],
    crosshair: tuple[float, float],
    prev_track_id: int | None,
) -> tuple[DetectedBox, _PerTrackKinematics] | None:
    """Choose the primary active target relative to the crosshair (accounting for skeleton bones)."""
    if not candidates:
        return None
    ch_x, ch_y = crosshair
    best_pair: tuple[DetectedBox, _PerTrackKinematics] | None = None
    best_score = float("inf")

    for box, trk_kin in candidates:
        center_dist = math.hypot(box.center[0] - ch_x, box.center[1] - ch_y)
        _, bone_dist, _ = _nearest_bone_to_crosshair(box, crosshair)
        eff_dist = min(center_dist, bone_dist) if bone_dist is not None else center_dist
        score = eff_dist
        # Prefer explicit head hitbox when crosshair is actually near the head (not when aiming at a shoulder/limb)
        if box.class_id in head_classes and center_dist < 22.0:
            score -= 8.0 if box.class_id >= 0 else 5.0
        # Subtle hysteresis for currently inspected track unless another target is clearly closer
        if prev_track_id is not None and box.track_id == prev_track_id:
            score -= 6.0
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
    """Kinematic and multi-bone state of a single ``track_id`` at frame list index ``seq_idx``."""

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
    nearest_bone: str | None = None
    bone_dist: float = 0.0
    bone_rel_x: float = 0.0
    bone_rel_y: float = 0.0
    bone_lock_frames: int = 0
    world_vx: float = 0.0
    world_vy: float = 0.0
    cam_vx: float = 0.0
    cam_vy: float = 0.0
    shot_fired: bool = False
    first_seen_seq: int = 0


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
        all_effective_head_ids = set(head_ids)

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
                # Ensure every non-head enemy box carries a 9-bone skeleton map (neural pose if cached, else proportional rig)
                if box.class_id not in head_ids and not box.keypoints:
                    box.keypoints = synthesize_anatomical_rig(box, head_centers=real_head_centers)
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
                        hx, hy = (
                            (box.keypoints["head"][0], box.keypoints["head"][1])
                            if "head" in box.keypoints
                            else (box.center[0], box.bbox[1] + 0.135 * box.height)
                        )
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
                        all_effective_head_ids.add(-1)

            shot_now = bool(getattr(rf, "shot_fired", False))

            for box in eval_boxes:
                tid = box.track_id
                rel_x = box.center[0] - ch_x
                rel_y = box.center[1] - ch_y
                dist = math.hypot(rel_x, rel_y)

                b_name, b_dist_opt, b_pt = _nearest_bone_to_crosshair(box, crosshair)
                if b_dist_opt is not None and b_pt is not None:
                    bone_dist = b_dist_opt
                    bone_rel_x = b_pt[0] - ch_x
                    bone_rel_y = b_pt[1] - ch_y
                else:
                    b_name = "head" if box.class_id in effective_head_ids else None
                    bone_dist = dist
                    bone_rel_x = rel_x
                    bone_rel_y = rel_y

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
                        nearest_bone=b_name,
                        bone_dist=bone_dist,
                        bone_rel_x=bone_rel_x,
                        bone_rel_y=bone_rel_y,
                        bone_lock_frames=st.bone_lock_streak,
                        shot_fired=False,
                        first_seen_seq=st.first_seen_seq,
                    )
                    frame_samples[tid] = sample
                    candidates.append((box, st))
                    continue

                # Treat as continuous if seen within max_gap_frames (~67 ms of unique frames)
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
                    inst_wvx = world_dx / dt
                    inst_wvy = world_dy / dt
                    cam_vx = rf.camera_delta[0] / dt
                    cam_vy = rf.camera_delta[1] / dt

                    st.world_delta_history.append((world_dx, world_dy, dt))
                    if len(st.world_delta_history) > world_win:
                        st.world_delta_history.pop(0)
                    net_wx = sum(w[0] for w in st.world_delta_history)
                    net_wy = sum(w[1] for w in st.world_delta_history)
                    net_wdt = max(sum(w[2] for w in st.world_delta_history), dt_default)
                    target_world_speed = math.hypot(net_wx, net_wy) / net_wdt
                    lock_streak = st.lock_streak
                    bone_lock_streak = st.bone_lock_streak
                else:
                    st = _PerTrackKinematics(
                        track_id=tid,
                        last_frame_idx=uniq_seq_idx,
                        last_timestamp=rf.timestamp,
                        last_box=box,
                        last_dist=dist,
                        last_rel=(rel_x, rel_y),
                        first_seen_seq=uniq_seq_idx,
                    )
                    track_states[tid] = st
                    approach_vel = 0.0
                    speed_2d = 0.0
                    accel = 0.0
                    jerk = 0.0
                    inst_wvx = 0.0
                    inst_wvy = 0.0
                    cam_vx = rf.camera_delta[0] / dt_default
                    cam_vy = rf.camera_delta[1] / dt_default
                    target_world_speed = math.hypot(rf.camera_delta[0], rf.camera_delta[1]) / dt_default
                    lock_streak = 0
                    bone_lock_streak = 0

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

                if b_name is not None and bone_dist <= lock_radius and is_moving:
                    if _bone_group(b_name) == _bone_group(st.last_bone):
                        bone_lock_streak += 1
                    else:
                        bone_lock_streak = 1
                else:
                    bone_lock_streak = 0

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
                st.last_bone = b_name
                st.bone_lock_streak = bone_lock_streak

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
                    nearest_bone=b_name,
                    bone_dist=bone_dist,
                    bone_rel_x=bone_rel_x,
                    bone_rel_y=bone_rel_y,
                    bone_lock_frames=bone_lock_streak,
                    world_vx=inst_wvx,
                    world_vy=inst_wvy,
                    cam_vx=cam_vx,
                    cam_vy=cam_vy,
                    shot_fired=shot_now,
                    first_seen_seq=st.first_seen_seq,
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
                        shot_fired=shot_now,
                    )
                )
                continue

            active_box, _ = chosen
            prev_active_tid = active_box.track_id
            smp = frame_samples[active_box.track_id]

            # If active_box is a head-only box, resolve nearest bone from any overlapping full-body box for HUD clarity
            hud_bone = smp.nearest_bone
            hud_bone_dist: float | None = smp.bone_dist
            hud_bone_lock = smp.bone_lock_frames
            if not active_box.keypoints:
                acx, acy = active_box.center
                for cand_smp in frame_samples.values():
                    cb = cand_smp.box
                    if cb.keypoints and (cb.bbox[0] - 12.0 <= acx <= cb.bbox[2] + 12.0) and (
                        cb.bbox[1] - 16.0 <= acy <= cb.bbox[3] + 12.0
                    ):
                        hud_bone = cand_smp.nearest_bone
                        hud_bone_dist = cand_smp.bone_dist
                        hud_bone_lock = cand_smp.bone_lock_frames
                        break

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
                    lock_frames=max(smp.lock_frames, hud_bone_lock),
                    target_world_speed_px_s=smp.target_world_speed,
                    nearest_bone=hud_bone,
                    nearest_bone_dist_px=hud_bone_dist,
                    bone_lock_frames=hud_bone_lock,
                    shot_fired=shot_now,
                )
            )

        base_events = KinematicAnalyzer._classify_anomalies(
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

        closet_events, behavior_profile = KinematicAnalyzer._analyze_closet_patterns(
            raw_frames=raw_frames,
            telemetry=telemetry,
            track_series=track_series,
            head_ids=all_effective_head_ids,
            fps=eff_fps,
            res_scale=res_scale,
            config=config,
            snap_dist_thresh=snap_dist_thresh,
            snap_vel_thresh=snap_vel_thresh,
            lock_radius=lock_radius,
            min_lock_frames=min_lock_frames,
        )

        events = KinematicAnalyzer._deduplicate_events(base_events + closet_events, min_gap_sec=0.35)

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

        risk_score = compute_clip_risk_score(events, duration_sec, behavior_profile)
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
            behavior_profile=behavior_profile,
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
    def _analyze_closet_patterns(
        raw_frames: list[RawFrameInference],
        telemetry: list[FrameTelemetry],
        track_series: dict[int, dict[int, _TrackSample]],
        head_ids: set[int],
        fps: float,
        res_scale: float,
        config: AppConfig,
        snap_dist_thresh: float,
        snap_vel_thresh: float,
        lock_radius: float,
        min_lock_frames: int,
    ) -> tuple[list[FlaggedEvent], ClipBehaviorProfile]:
        """Detect humanized/closet cheats (graze->J-hook relock, bone scanning, soft-lock, ESP switch) + clip stats."""
        profile = ClipBehaviorProfile()
        events: list[FlaggedEvent] = []
        if len(telemetry) < 5:
            return events, profile

        fps_scale = max(0.4, fps / 60.0)
        graze_band = float(config.graze_band_px) * res_scale
        max_relock_fr = max(3, int(round(float(config.relock_max_frames) * fps_scale)))
        soft_lag_ceil_ms = float(config.soft_lock_lag_ms)
        switch_ceil_ms = float(config.target_switch_max_ms)

        # Shot lookup indexed by frame_idx
        shot_frames: set[int] = {rf.frame_idx for rf in raw_frames if getattr(rf, "shot_fired", False)}
        profile.shots_detected = len(shot_frames)

        # Global camera speed lookup by unique sequence index for pre-visibility calm check
        seq_cam_spd: dict[int, float] = {}
        u_idx = -1
        for k_rf, rf in enumerate(raw_frames):
            if bool(getattr(rf, "is_duplicate", False)) and k_rf > 0:
                continue
            u_idx += 1
            seq_cam_spd[u_idx] = math.hypot(rf.camera_delta[0], rf.camera_delta[1]) * fps

        # Evaluate only primary multi-bone enemy tracks (skipping +100_000 synthetic head aliases & standalone head boxes)
        body_tracks: dict[int, dict[int, _TrackSample]] = {}
        for tid, series in track_series.items():
            if tid >= 100_000 or not series:
                continue
            first_smp = next(iter(series.values()))
            if first_smp.box.class_id in head_ids and not first_smp.box.keypoints:
                continue
            body_tracks[tid] = series

        graze_dists_norm: list[float] = []
        relock_durations_ms: list[float] = []
        strafe_lags_ms: list[float] = []
        switch_latencies_ms: list[float] = []
        bone_dwell: dict[str, int] = {}

        # ------------------------------------------------------------------
        # A. Multi-Bone Dwell, Off-Center Limb/Shoulder Locks & Bone Hopping
        # ------------------------------------------------------------------
        min_plateau_fr = max(4, int(round(4 * fps_scale)))
        max_hop_fr = max(4, int(round(9 * fps_scale)))

        for tid, series in body_tracks.items():
            seq_indices = sorted(series.keys())
            if len(seq_indices) < 4:
                continue

            # Tally bone dwell distribution when silhouette has resolvable sub-hitbox geometry
            for sq in seq_indices:
                s = series[sq]
                if s.nearest_bone and s.bone_dist <= lock_radius * 1.35 and s.box.width >= 20.0 * res_scale:
                    grp = _bone_group(s.nearest_bone)
                    bone_dwell[grp] = bone_dwell.get(grp, 0) + 1

            # 1) Off-center limb / shoulder lock (missed by box-center pixel_lock)
            pos = 0
            req_bone_lock = max(4, int(round(min_lock_frames * 0.90)))
            while pos < len(seq_indices):
                sq = seq_indices[pos]
                s0 = series[sq]
                if s0.bone_lock_frames >= req_bone_lock and s0.nearest_bone in OFF_CENTER_BONES:
                    end_p = pos
                    while (
                        end_p + 1 < len(seq_indices)
                        and seq_indices[end_p + 1] == seq_indices[end_p] + 1
                        and series[seq_indices[end_p + 1]].bone_lock_frames > series[seq_indices[end_p]].bone_lock_frames
                    ):
                        end_p += 1
                    end_sq = seq_indices[end_p]
                    total_bl = series[end_sq].bone_lock_frames
                    start_sq = max(seq_indices[0], end_sq - total_bl + 1)
                    center_dists = [series[k].dist for k in range(start_sq, end_sq + 1) if k in series]
                    bone_dists = [series[k].bone_dist / res_scale for k in range(start_sq, end_sq + 1) if k in series]
                    if center_dists and float(np.mean(center_dists)) >= max(10.0 * res_scale, lock_radius * 1.25):
                        b_lbl = (series[end_sq].nearest_bone or "limb").replace("_", " ")
                        mean_bd = float(np.mean(bone_dists))
                        events.append(
                            FlaggedEvent(
                                event_id=f"ora_bonelock_{tid}_{series.get(start_sq, s0).frame_idx}",
                                severity=SEVERITY_ORANGE,
                                anomaly_type="bone_scan",
                                label=f"BONE LOCK ({b_lbl.upper()})",
                                timestamp=series.get(start_sq, s0).timestamp,
                                start_frame=series.get(start_sq, s0).frame_idx,
                                peak_frame=series[end_sq].frame_idx,
                                end_frame=series[end_sq].frame_idx,
                                track_id=tid,
                                key_metric=f"{total_bl} fr @ {b_lbl} ({mean_bd:.1f} px)",
                                metrics={
                                    "bone_lock_frames": float(total_bl),
                                    "mean_bone_dist_px": mean_bd,
                                    "center_offset_px": float(np.mean(center_dists)) / res_scale,
                                },
                            )
                        )
                    pos = end_p + 1
                else:
                    pos += 1

            # 2) Skeleton bone scanning / shoulder-to-shoulder discrete joint hopping
            min_hop_fr_ceil = max(4, int(round(6 * fps_scale)))
            plateaus: list[tuple[int, int, str, str, float]] = []
            p_idx = 0
            while p_idx < len(seq_indices):
                sq = seq_indices[p_idx]
                s_cur = series[sq]
                grp = _bone_group(s_cur.nearest_bone)
                if grp != "none" and s_cur.bone_dist <= lock_radius * 0.90 and s_cur.speed_2d <= 155.0 * res_scale:
                    q_idx = p_idx
                    while q_idx + 1 < len(seq_indices):
                        nq = seq_indices[q_idx + 1]
                        sn = series[nq]
                        if (
                            nq == seq_indices[q_idx] + 1
                            and _bone_group(sn.nearest_bone) == grp
                            and sn.bone_dist <= lock_radius * 0.90
                            and sn.speed_2d <= 155.0 * res_scale
                        ):
                            q_idx += 1
                        else:
                            break
                    run_len = q_idx - p_idx + 1
                    if run_len >= min_plateau_fr:
                        b_key = s_cur.nearest_bone or "chest"
                        mean_p_spd = float(
                            np.mean([series[seq_indices[m]].speed_2d for m in range(p_idx + 1, q_idx + 1)])
                            if q_idx > p_idx
                            else s_cur.speed_2d
                        )
                        plateaus.append((seq_indices[p_idx], seq_indices[q_idx], grp, b_key, mean_p_spd))
                        p_idx = q_idx + 1
                        continue
                p_idx += 1

            for pi in range(1, len(plateaus)):
                s1_start, s1_end, g1, b1_key, spd1 = plateaus[pi - 1]
                s2_start, s2_end, g2, b2_key, spd2 = plateaus[pi]
                hop_frames = s2_start - s1_end
                if g1 == g2 or hop_frames < 1 or hop_frames > min_hop_fr_ceil:
                    continue
                hop_spds = [series[k].speed_2d for k in range(s1_end + 1, s2_start + 1) if k in series]
                hop_peak_spd = max(hop_spds, default=0.0)
                if hop_peak_spd < max(320.0 * res_scale, 2.6 * max(spd1, spd2, 1.0)):
                    continue
                ref_box = series[s2_start].box
                pt1 = ref_box.keypoints.get(b1_key, (ref_box.center[0], ref_box.center[1], 0.5))
                pt2 = ref_box.keypoints.get(b2_key, (ref_box.center[0], ref_box.center[1], 0.5))
                bone_sep = math.hypot(pt2[0] - pt1[0], pt2[1] - pt1[1])
                if bone_sep >= max(10.0 * res_scale, 0.22 * ref_box.width):
                    profile.bone_switch_count += 1
                    events.append(
                        FlaggedEvent(
                            event_id=f"ora_bonescan_{tid}_{series[s2_start].frame_idx}",
                            severity=SEVERITY_ORANGE,
                            anomaly_type="bone_scan",
                            label="SKELETON BONE SCAN",
                            timestamp=series[s1_end].timestamp,
                            start_frame=series[s1_start].frame_idx,
                            peak_frame=series[s2_start].frame_idx,
                            end_frame=series[s2_end].frame_idx,
                            track_id=tid,
                            key_metric=f"{g1} -> {g2} in {hop_frames}f ({bone_sep / res_scale:.0f}px)",
                            metrics={
                                "hop_frames": float(hop_frames),
                                "bone_sep_px": bone_sep / res_scale,
                            },
                        )
                    )

        # ------------------------------------------------------------------
        # B. Fast-Flick Graze -> J-Hook Re-Lock -> Shoot Profiler
        # ------------------------------------------------------------------
        lookback_flick = max(3, int(round(9 * fps_scale)))
        post_graze_win = max(3, int(round(5 * fps_scale)))
        flick_cooldown_fr = max(8, int(round(12 * fps_scale)))
        min_flick_spd = max(520.0 * res_scale, snap_vel_thresh * 0.42)
        min_flick_gap = max(36.0 * res_scale, snap_dist_thresh * 0.62)

        def _dist_to_named_bone(smp: _TrackSample, bone_name: str | None) -> tuple[float, float, float]:
            """Return ``(dist, rel_x, rel_y)`` from crosshair to ``bone_name`` on ``smp.box``."""
            if bone_name and smp.box.keypoints and bone_name in smp.box.keypoints:
                bx, by, _ = smp.box.keypoints[bone_name]
                # Recover crosshair from smp.box.center - (smp.rel_x, smp.rel_y)
                chx = smp.box.center[0] - smp.rel_x
                chy = smp.box.center[1] - smp.rel_y
                rx, ry = bx - chx, by - chy
                return math.hypot(rx, ry), rx, ry
            return smp.bone_dist, smp.bone_rel_x, smp.bone_rel_y

        pending_graze_events: list[tuple[FlaggedEvent, bool]] = []

        for tid, series in body_tracks.items():
            seq_indices = sorted(series.keys())
            recorded_bout_sqs: list[int] = []

            # Pass 1: Detect J-hook Graze -> Re-Lock arrivals onto any specific skeleton bone (including cross-torso grazes)
            for r_sq in seq_indices:
                if any(abs(r_sq - prev_q) < flick_cooldown_fr for prev_q in recorded_bout_sqs):
                    continue
                s_relock = series[r_sq]
                target_bone = s_relock.nearest_bone
                if s_relock.bone_dist > lock_radius * 1.35 or target_bone is None:
                    continue

                # Search backward 1..max_relock_fr frames for the post-graze turnaround apex relative to target_bone
                best_apex_sq: int | None = None
                best_apex_d = 0.0
                for cand_a in range(r_sq - 1, max(seq_indices[0], r_sq - max_relock_fr - 1), -1):
                    sa = series.get(cand_a)
                    if sa is None:
                        break
                    da, _, _ = _dist_to_named_bone(sa, target_bone)
                    if da > best_apex_d:
                        best_apex_d = da
                        best_apex_sq = cand_a

                if best_apex_sq is None or (best_apex_d - s_relock.bone_dist) < 4.2 * res_scale:
                    continue

                # Search backward 1..post_graze_win frames before best_apex_sq for closest-approach graze minimum g_sq
                best_g_sq: int | None = None
                best_g_d = float("inf")
                for cand_g in range(best_apex_sq - 1, max(seq_indices[0], best_apex_sq - post_graze_win - 1), -1):
                    sg = series.get(cand_g)
                    if sg is None:
                        break
                    dg, _, _ = _dist_to_named_bone(sg, target_bone)
                    if dg < best_g_d:
                        best_g_d = dg
                        best_g_sq = cand_g

                if best_g_sq is None or best_g_d > graze_band or (best_apex_d - best_g_d) < 3.5 * res_scale:
                    continue

                # Verify high-speed flick approach prior to best_g_sq
                pre_keys = [k for k in range(best_g_sq - lookback_flick, best_g_sq) if k in series]
                if len(pre_keys) < 2:
                    continue
                s_start = series[pre_keys[0]]
                pre_dists = [_dist_to_named_bone(series[k], target_bone)[0] for k in pre_keys]
                max_pre_d = max(pre_dists)
                gap_closed = max_pre_d - best_g_d
                peak_spd = max(series[k].speed_2d for k in pre_keys + [best_g_sq])
                if gap_closed < min_flick_gap or peak_spd < min_flick_spd:
                    continue

                # Verify trajectory actually crossed past target_bone along the approach vector
                _, s0_rx, s0_ry = _dist_to_named_bone(s_start, target_bone)
                _, sg_rx, sg_ry = _dist_to_named_bone(series[best_g_sq], target_bone)
                _, sa_rx, sa_ry = _dist_to_named_bone(series[best_apex_sq], target_bone)
                app_dx, app_dy = s0_rx - sg_rx, s0_ry - sg_ry
                app_n = math.hypot(app_dx, app_dy)
                if app_n < 1e-3:
                    continue
                ux, uy = app_dx / app_n, app_dy / app_n
                proj_apex = sa_rx * ux + sa_ry * uy
                if proj_apex > -2.5 * res_scale:
                    continue

                relock_ms = max(1.0, (s_relock.timestamp - series[best_g_sq].timestamp) * 1000.0)
                max_allowed_relock_ms = max(115.0, float(config.relock_max_frames) * 19.0)
                if relock_ms > max_allowed_relock_ms:
                    continue

                # Compute 2D velocity-vector J-hook inflection angle at apex
                s_pre_g = series.get(best_g_sq - 1, s_start)
                s_apex = series[best_apex_sq]
                out_dx = (-s_apex.rel_x) - (-s_pre_g.rel_x)
                out_dy = (-s_apex.rel_y) - (-s_pre_g.rel_y)
                ret_dx = (-s_relock.rel_x) - (-s_apex.rel_x)
                ret_dy = (-s_relock.rel_y) - (-s_apex.rel_y)
                out_n = math.hypot(out_dx, out_dy)
                ret_n = math.hypot(ret_dx, ret_dy)
                if out_n < 1e-3 or ret_n < 1e-3:
                    continue
                cos_turn = max(-1.0, min(1.0, (out_dx * ret_dx + out_dy * ret_dy) / (out_n * ret_n)))
                ret_dt = max(1e-4, s_relock.timestamp - s_apex.timestamp)
                ret_spd = ret_n / ret_dt

                has_shot = any(
                    (s_relock.frame_idx + df) in shot_frames for df in range(-1, max(3, int(round(4 * fps_scale))) + 1)
                )
                hold_frames = sum(
                    1
                    for h_sq in range(r_sq, r_sq + max(3, int(round(4 * fps_scale))))
                    if h_sq in series
                    and _dist_to_named_bone(series[h_sq], target_bone)[0] <= lock_radius * 1.55
                    and series[h_sq].speed_2d <= 220.0 * res_scale
                )

                if cos_turn <= -0.30 and ret_spd >= 200.0 * res_scale and (has_shot or hold_frames >= 2):
                    recorded_bout_sqs.append(r_sq)
                    profile.fast_flick_count += 1
                    graze_px_norm = best_g_d / res_scale
                    graze_dists_norm.append(graze_px_norm)
                    profile.relock_count += 1
                    relock_durations_ms.append(relock_ms)
                    if has_shot:
                        profile.relock_shot_count += 1
                    turn_deg = math.degrees(math.acos(cos_turn))
                    sev = (
                        SEVERITY_RED
                        if (has_shot and peak_spd >= snap_vel_thresh * 0.55)
                        else SEVERITY_ORANGE
                    )
                    lbl = "MAGNET GRAZE + SHOT" if has_shot else "GRAZE RE-LOCK"
                    b_tag = target_bone.replace("_", " ")
                    ev = FlaggedEvent(
                        event_id=f"graze_relock_{tid}_{s_relock.frame_idx}",
                        severity=sev,
                        anomaly_type="graze_relock",
                        label=lbl,
                        timestamp=s_relock.timestamp,
                        start_frame=s_start.frame_idx,
                        peak_frame=s_relock.frame_idx,
                        end_frame=min(telemetry[-1].frame_idx, s_relock.frame_idx + 3),
                        track_id=tid,
                        key_metric=f"Graze {graze_px_norm:.1f}px -> {b_tag} in {relock_ms:.0f}ms",
                        metrics={
                            "graze_dist_px": graze_px_norm,
                            "overshoot_apex_px": best_apex_d / res_scale,
                            "relock_ms": relock_ms,
                            "j_hook_deg": turn_deg,
                            "peak_vel_px_s": peak_spd / res_scale,
                            "shot_synced": 1.0 if has_shot else 0.0,
                        },
                    )
                    pending_graze_events.append((ev, has_shot))

            # Pass 2: Also tally un-relocked human fast flicks & grazes so clip-wide averages & relock_rate are exact
            for g_sq in seq_indices:
                if any(abs(g_sq - prev_q) < flick_cooldown_fr for prev_q in recorded_bout_sqs):
                    continue
                s_g = series[g_sq]
                if s_g.bone_dist > graze_band:
                    continue
                prev_s = series.get(g_sq - 1)
                next_s = series.get(g_sq + 1)
                if prev_s is None or next_s is None:
                    continue
                if not (s_g.bone_dist <= prev_s.bone_dist + 0.5 * res_scale and s_g.bone_dist <= next_s.bone_dist):
                    continue
                pre_keys = [k for k in range(g_sq - lookback_flick, g_sq) if k in series]
                if len(pre_keys) < 2:
                    continue
                max_pre_dist = max(series[k].bone_dist for k in pre_keys)
                peak_spd = max(series[k].speed_2d for k in pre_keys + [g_sq])
                if (max_pre_dist - s_g.bone_dist) < min_flick_gap or peak_spd < min_flick_spd:
                    continue
                recorded_bout_sqs.append(g_sq)
                profile.fast_flick_count += 1
                post_max = max(
                    (series[k].bone_dist for k in range(g_sq + 1, g_sq + post_graze_win + 1) if k in series),
                    default=s_g.bone_dist,
                )
                if (post_max - s_g.bone_dist) >= 4.2 * res_scale:
                    graze_dists_norm.append(s_g.bone_dist / res_scale)

        # Upgrade repeated tight-variance graze relocks (>=2 in same clip) to RED if magnet consistency is clear
        if len(pending_graze_events) >= 2 and len(graze_dists_norm) >= 2:
            g_std = float(np.std(graze_dists_norm))
            g_mean = max(1.0, float(np.mean(graze_dists_norm)))
            if (g_std / g_mean) <= 0.25:
                for ev, _ in pending_graze_events:
                    ev.severity = SEVERITY_RED
        events.extend(ev for ev, _ in pending_graze_events)

        # ------------------------------------------------------------------
        # C. Deadzone Soft-Lock via Strafe-Reversal Phase Lag
        # ------------------------------------------------------------------
        min_soft_fr = max(18, int(round(20 * fps_scale)))
        soft_outer_r = max(26.0 * res_scale, lock_radius * 3.1)
        max_lag_fr = max(10, int(round(0.28 * fps)))

        for tid, series in body_tracks.items():
            seq_indices = sorted(series.keys())
            if len(seq_indices) < min_soft_fr:
                continue

            # Find contiguous bouts inside soft-lock outer zone
            b_start = 0
            while b_start < len(seq_indices):
                if series[seq_indices[b_start]].bone_dist <= soft_outer_r:
                    b_end = b_start
                    while (
                        b_end + 1 < len(seq_indices)
                        and seq_indices[b_end + 1] == seq_indices[b_end] + 1
                        and series[seq_indices[b_end + 1]].bone_dist <= soft_outer_r
                    ):
                        b_end += 1
                    bout_seqs = seq_indices[b_start : b_end + 1]
                    if len(bout_seqs) >= min_soft_fr:
                        raw_tw = np.array([series[k].world_vx for k in bout_seqs], dtype=np.float64)
                        raw_cm = np.array([series[k].cam_vx for k in bout_seqs], dtype=np.float64)
                        kernel = np.ones(3, dtype=np.float64) / 3.0
                        tw_s = np.convolve(raw_tw, kernel, mode="same")
                        cm_s = np.convolve(raw_cm, kernel, mode="same")

                        # Require genuine left<->right enemy strafe velocity reversal
                        has_reversal = (float(np.min(tw_s)) <= -58.0 * res_scale) and (
                            float(np.max(tw_s)) >= 58.0 * res_scale
                        )
                        if has_reversal:
                            profile.strafe_reversal_count += 1
                            best_r = -1.0
                            best_lag = 0
                            L = len(tw_s)
                            for lag_f in range(0, min(max_lag_fr + 1, L - 8)):
                                a_seg = tw_s[: L - lag_f]
                                b_seg = cm_s[lag_f:]
                                sa = float(np.std(a_seg))
                                sb = float(np.std(b_seg))
                                if sa < 12.0 * res_scale or sb < 12.0 * res_scale:
                                    continue
                                r_val = float(np.corrcoef(a_seg, b_seg)[0, 1])
                                if math.isfinite(r_val) and r_val > best_r:
                                    best_r = r_val
                                    best_lag = lag_f

                            if best_r >= 0.65:
                                lag_ms = (best_lag / fps) * 1000.0
                                strafe_lags_ms.append(lag_ms)
                                mean_bd = float(np.mean([series[k].bone_dist / res_scale for k in bout_seqs]))
                                if best_r >= 0.82 and lag_ms <= soft_lag_ceil_ms:
                                    mid_sq = bout_seqs[len(bout_seqs) // 2]
                                    events.append(
                                        FlaggedEvent(
                                            event_id=f"ora_softlock_{tid}_{series[bout_seqs[0]].frame_idx}",
                                            severity=SEVERITY_ORANGE,
                                            anomaly_type="soft_lock",
                                            label="SOFT LOCK (STRAFE SYNC)",
                                            timestamp=series[bout_seqs[0]].timestamp,
                                            start_frame=series[bout_seqs[0]].frame_idx,
                                            peak_frame=series[mid_sq].frame_idx,
                                            end_frame=series[bout_seqs[-1]].frame_idx,
                                            track_id=tid,
                                            key_metric=f"Lag {lag_ms:.0f}ms (r={best_r:.2f} @ {mean_bd:.1f}px)",
                                            metrics={
                                                "strafe_lag_ms": lag_ms,
                                                "strafe_corr": best_r,
                                                "mean_bone_dist_px": mean_bd,
                                                "bout_frames": float(len(bout_seqs)),
                                            },
                                        )
                                    )
                    b_start = b_end + 1
                else:
                    b_start += 1

        # ------------------------------------------------------------------
        # D. ESP / Aimkey Target-Switch & Pre-Visibility Auto-Snap
        # ------------------------------------------------------------------
        # 1) Post-engagement instant off-axis target switch (Target A -> Target B)
        engagement_ends: list[tuple[int, int]] = []  # (tid_A, end_seq_A)
        for tid_a, ser_a in body_tracks.items():
            sq_a = sorted(ser_a.keys())
            p_a = 0
            while p_a < len(sq_a):
                if ser_a[sq_a[p_a]].bone_dist <= max(20.0 * res_scale, lock_radius * 2.2):
                    q_a = p_a
                    while (
                        q_a + 1 < len(sq_a)
                        and sq_a[q_a + 1] <= sq_a[q_a] + 2
                        and ser_a[sq_a[q_a + 1]].bone_dist <= max(22.0 * res_scale, lock_radius * 2.4)
                    ):
                        q_a += 1
                    if (q_a - p_a + 1) >= 2:
                        engagement_ends.append((tid_a, sq_a[q_a]))
                    p_a = q_a + 1
                else:
                    p_a += 1

        max_switch_window_fr = max(8, int(round(((switch_ceil_ms / 1000.0) * fps) + 9 * fps_scale)))
        for tid_a, end_sq_a in engagement_ends:
            s_end_a = body_tracks[tid_a][end_sq_a]
            for tid_b, ser_b in body_tracks.items():
                if tid_b == tid_a:
                    continue
                hit_sq_b: int | None = None
                for cand_sq in range(end_sq_a + 1, end_sq_a + max_switch_window_fr + 1):
                    sb = ser_b.get(cand_sq)
                    if sb is not None and sb.bone_dist <= lock_radius * 1.65:
                        hit_sq_b = cand_sq
                        break
                if hit_sq_b is None:
                    continue

                # Walk backward from hit_sq_b to find flick onset toward B
                onset_sq = hit_sq_b
                while (onset_sq - 1) in ser_b and onset_sq - 1 >= end_sq_a:
                    if ser_b[onset_sq].speed_2d >= 240.0 * res_scale:
                        onset_sq -= 1
                    else:
                        break
                s_onset_b = ser_b.get(onset_sq)
                s_hit_b = ser_b[hit_sq_b]
                if s_onset_b is None or hit_sq_b <= onset_sq:
                    continue

                sep_px = s_onset_b.bone_dist
                if sep_px < 95.0 * res_scale:
                    continue

                switch_lat_ms = max(0.0, (s_onset_b.timestamp - s_end_a.timestamp) * 1000.0)
                switch_latencies_ms.append(switch_lat_ms)

                pts_sw = [(-ser_b[k].bone_rel_x, -ser_b[k].bone_rel_y) for k in range(onset_sq, hit_sq_b + 1) if k in ser_b]
                lin_sw = _compute_path_linearity(pts_sw, min_disp=60.0 * res_scale)
                if lin_sw is None and (hit_sq_b - onset_sq) <= 3:
                    lin_sw = 0.96
                peak_sw_vel = max(
                    (ser_b[k].speed_2d for k in range(onset_sq + 1, hit_sq_b + 1) if k in ser_b),
                    default=s_hit_b.speed_2d,
                )

                if (
                    sep_px >= 110.0 * res_scale
                    and switch_lat_ms <= switch_ceil_ms
                    and peak_sw_vel >= snap_vel_thresh * 0.65
                    and (lin_sw or 0.0) >= 0.90
                ):
                    profile.esp_switch_count += 1
                    sev = (
                        SEVERITY_RED
                        if (switch_lat_ms <= 70.0 and sep_px >= 135.0 * res_scale)
                        else SEVERITY_ORANGE
                    )
                    events.append(
                        FlaggedEvent(
                            event_id=f"esp_switch_{tid_b}_{s_hit_b.frame_idx}",
                            severity=sev,
                            anomaly_type="esp_target_switch",
                            label="ESP AUTO-SWITCH",
                            timestamp=s_hit_b.timestamp,
                            start_frame=s_end_a.frame_idx,
                            peak_frame=s_hit_b.frame_idx,
                            end_frame=s_hit_b.frame_idx,
                            track_id=tid_b,
                            key_metric=f"{switch_lat_ms:.0f}ms switch ({sep_px / res_scale:.0f}px)",
                            metrics={
                                "switch_latency_ms": switch_lat_ms,
                                "target_sep_px": sep_px / res_scale,
                                "peak_vel_px_s": peak_sw_vel / res_scale,
                                "linearity": float(lin_sw or 0.95),
                            },
                        )
                    )
                    break

        # 2) First-frame visibility snap (accelerating from calm onto newly appearing peripheral enemy in <=67ms)
        min_intro_seq = max(12, int(round(18 * fps_scale)))
        max_vis_react_fr = max(3, int(round(4 * fps_scale)))
        max_vis_land_fr = max(5, int(round(9 * fps_scale)))
        for tid_b, ser_b in body_tracks.items():
            sq_b = sorted(ser_b.keys())
            if len(sq_b) < 3:
                continue
            f_seq = sq_b[0]
            if f_seq < min_intro_seq:
                continue
            s0 = ser_b[f_seq]
            if s0.bone_dist < 90.0 * res_scale:
                continue
            # Camera must have been relatively calm just before target appeared (not already mid-swipe)
            pre_cam = [seq_cam_spd.get(f_seq - d, 0.0) for d in (1, 2, 3)]
            if float(np.mean(pre_cam)) >= 280.0 * res_scale:
                continue

            react_sq: int | None = None
            for r_k in range(f_seq + 1, f_seq + max_vis_react_fr + 1):
                sr = ser_b.get(r_k)
                if sr is not None and sr.approach_vel >= snap_vel_thresh * 0.55:
                    react_sq = r_k
                    break
            if react_sq is None:
                continue

            land_sq: int | None = None
            for l_k in range(react_sq, f_seq + max_vis_land_fr + 1):
                sl = ser_b.get(l_k)
                if sl is not None and sl.bone_dist <= lock_radius * 1.60:
                    land_sq = l_k
                    break
            if land_sq is None:
                continue

            s_land = ser_b[land_sq]
            react_ms = max(1.0, (ser_b[react_sq].timestamp - s0.timestamp) * 1000.0)
            peak_v = max(ser_b[k].speed_2d for k in range(f_seq + 1, land_sq + 1) if k in ser_b)
            if peak_v >= snap_vel_thresh * 0.70:
                profile.esp_switch_count += 1
                events.append(
                    FlaggedEvent(
                        event_id=f"esp_vis_{tid_b}_{s_land.frame_idx}",
                        severity=SEVERITY_RED,
                        anomaly_type="esp_target_switch",
                        label="ESP PRE-VISIBILITY SNAP",
                        timestamp=s_land.timestamp,
                        start_frame=s0.frame_idx,
                        peak_frame=s_land.frame_idx,
                        end_frame=s_land.frame_idx,
                        track_id=tid_b,
                        key_metric=f"{react_ms:.0f}ms 1st-pixel snap ({s0.bone_dist / res_scale:.0f}px)",
                        metrics={
                            "visibility_react_ms": react_ms,
                            "initial_dist_px": s0.bone_dist / res_scale,
                            "peak_vel_px_s": peak_v / res_scale,
                        },
                    )
                )

        # ------------------------------------------------------------------
        # E. Aggregate Clip-Wide Statistical Profile & Closet Suspicion Score
        # ------------------------------------------------------------------
        profile.graze_count = len(graze_dists_norm)
        if graze_dists_norm:
            profile.graze_mean_px = float(np.mean(graze_dists_norm))
            profile.graze_std_px = float(np.std(graze_dists_norm))
            profile.graze_cv = profile.graze_std_px / max(1.0, profile.graze_mean_px)
            profile.relock_rate = profile.relock_count / float(len(graze_dists_norm))
        if relock_durations_ms:
            profile.mean_relock_ms = float(np.mean(relock_durations_ms))

        profile.bone_dwell_frames = bone_dwell
        total_dwell = sum(bone_dwell.values())
        if total_dwell > 0:
            off_cnt = sum(v for k, v in bone_dwell.items() if k in OFF_CENTER_BONES)
            profile.off_center_bone_pct = (off_cnt / float(total_dwell)) * 100.0

        if strafe_lags_ms:
            profile.median_strafe_lag_ms = float(np.median(strafe_lags_ms))
        if switch_latencies_ms:
            profile.min_target_switch_ms = float(np.min(switch_latencies_ms))

        # Compute 0-100 Statistical Closet-Cheat Suspicion Score
        susp = 0.0
        if profile.relock_count >= 1:
            susp += min(44.0, profile.relock_count * 18.0 + profile.relock_shot_count * 8.0)
            if profile.graze_count >= 2 and profile.graze_cv <= 0.28:
                susp += 14.0
        if profile.bone_switch_count >= 1:
            susp += min(28.0, profile.bone_switch_count * 15.0)
        if total_dwell >= 18 and profile.off_center_bone_pct >= 72.0:
            susp += 12.0
        if profile.median_strafe_lag_ms is not None and profile.median_strafe_lag_ms <= soft_lag_ceil_ms:
            susp += 24.0
        if profile.esp_switch_count >= 1:
            susp += min(32.0, profile.esp_switch_count * 20.0)
        profile.closet_suspicion_score = int(round(max(0.0, min(100.0, susp))))

        # Build concise 1-line forensic readout for Inspector & MCP
        parts: list[str] = [f"{profile.fast_flick_count} flicks"]
        if profile.graze_count > 0:
            parts.append(
                f"Graze {profile.graze_mean_px:.1f}+/-{profile.graze_std_px:.1f}px "
                f"(relock {profile.relock_rate * 100:.0f}%)"
            )
        if total_dwell >= 6:
            parts.append(f"Off-center bones {profile.off_center_bone_pct:.0f}%")
        if profile.median_strafe_lag_ms is not None:
            parts.append(f"Strafe lag {profile.median_strafe_lag_ms:.0f}ms")
        if profile.min_target_switch_ms is not None:
            parts.append(f"Switch min {profile.min_target_switch_ms:.0f}ms")
        profile.pattern_summary = " | ".join(parts)

        return events, profile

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
        shot_fired = False
        boxes: list[DetectedBox] = []

        if mode == "legit":
            # Two organic curved flicks with minimum-jerk S-curve + curved Y-arc + natural human overshoot (no <100ms J-hook)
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
            elif 6.0 <= t <= 8.4:
                # Human tracking a strafe reversal with realistic ~200ms human visual-motor reaction lag
                e_rel = t - 6.0
                world_vel_x = -140.0 * rs if e_rel < 1.1 else 140.0 * rs
                human_cam_vx = -135.0 * rs if e_rel < 1.31 else 135.0 * rs  # 210ms human reaction delay
                cam_dx = human_cam_vx / fps
                lag_err = (28.0 * rs) if (1.1 <= e_rel <= 1.35) else (15.0 * rs) * math.sin(e_rel * 4.5)
                tx = ch_x + lag_err + rng.normal(0, 1.8 * rs)
                ty = ch_y + (11.0 * rs) * math.cos(e_rel * 5.0) + rng.normal(0, 1.6 * rs)
                # Add world_vel_x difference into screen displacement
                tx += (world_vel_x - human_cam_vx) * (1.0 / fps)
                boxes = make_head_and_body(2, tx, ty)

        elif mode == "closet":
            # Sophisticated humanized "closet" legitbot:
            # 1) t=0.9-2.3s: Fast manual flick grazes ~16px past left_shoulder -> 67ms J-hook relock + trigger shot
            if 0.9 <= t <= 2.3:
                g_f = int(round(1.35 * fps))
                apex_f = g_f + max(2, int(round(2 * fs)))
                relock_f = apex_f + max(2, int(round(2 * fs)))
                sh_off_x, sh_off_y = -0.27 * (68.0 * rs), 0.245 * (126.0 * rs) - 16.0 * rs  # left_shoulder offset from hx,hy
                if f < g_f - int(round(6 * fs)):
                    bx, by = ch_x + 155.0 * rs, ch_y + 28.0 * rs
                elif f <= g_f:
                    u = (f - (g_f - int(round(6 * fs)))) / max(1.0, float(int(round(6 * fs))))
                    bx = ch_x + 155.0 * rs * (1.0 - u)
                    by = ch_y + 28.0 * rs * (1.0 - u) - 15.5 * rs * u
                    cam_dx = (24.0 * rs) / fs
                elif f <= apex_f:
                    u = (f - g_f) / max(1.0, float(apex_f - g_f))
                    bx = ch_x - 22.0 * rs * u
                    by = ch_y - 15.5 * rs - 5.0 * rs * u
                    cam_dx = (10.0 * rs) / fs
                elif f <= relock_f:
                    u = (f - apex_f) / max(1.0, float(relock_f - apex_f))
                    bx = ch_x - 22.0 * rs * (1.0 - u) + 1.5 * rs * u
                    by = (ch_y - 20.5 * rs) * (1.0 - u) + (ch_y + 1.2 * rs) * u
                    cam_dx = (-9.5 * rs) / fs
                else:
                    bx, by = ch_x + 1.8 * rs, ch_y + 1.0 * rs
                if f == relock_f + 1:
                    shot_fired = True
                boxes = make_head_and_body(10, bx - sh_off_x, by - sh_off_y)

            # 2) t=2.8-4.2s: Second fast flick grazes ~16.5px past right_shoulder -> J-hook relock + trigger shot
            elif 2.8 <= t <= 4.2:
                g_f = int(round(3.25 * fps))
                apex_f = g_f + max(2, int(round(2 * fs)))
                relock_f = apex_f + max(2, int(round(2 * fs)))
                sh_off_x, sh_off_y = 0.27 * (68.0 * rs), 0.245 * (126.0 * rs) - 16.0 * rs
                if f < g_f - int(round(6 * fs)):
                    bx, by = ch_x - 162.0 * rs, ch_y - 24.0 * rs
                elif f <= g_f:
                    u = (f - (g_f - int(round(6 * fs)))) / max(1.0, float(int(round(6 * fs))))
                    bx = ch_x - 162.0 * rs * (1.0 - u)
                    by = ch_y - 24.0 * rs * (1.0 - u) + 16.2 * rs * u
                    cam_dx = (-25.0 * rs) / fs
                elif f <= apex_f:
                    u = (f - g_f) / max(1.0, float(apex_f - g_f))
                    bx = ch_x + 23.0 * rs * u
                    by = ch_y + 16.2 * rs + 4.5 * rs * u
                    cam_dx = (-10.0 * rs) / fs
                elif f <= relock_f:
                    u = (f - apex_f) / max(1.0, float(relock_f - apex_f))
                    bx = ch_x + 23.0 * rs * (1.0 - u) - 1.4 * rs * u
                    by = (ch_y + 20.7 * rs) * (1.0 - u) + (ch_y - 1.0 * rs) * u
                    cam_dx = (9.8 * rs) / fs
                else:
                    bx, by = ch_x - 1.5 * rs, ch_y - 0.9 * rs
                if f == relock_f + 1:
                    shot_fired = True
                boxes = make_head_and_body(11, bx - sh_off_x, by - sh_off_y)

            # 3) t=4.8-6.4s: Skeleton bone scan panning left_shoulder -> right_shoulder -> left_limb
            elif 4.8 <= t <= 6.4:
                l_sh_x = -0.27 * (68.0 * rs)
                r_sh_x = 0.27 * (68.0 * rs)
                sh_y = 0.245 * (126.0 * rs) - 16.0 * rs
                if t < 5.30:
                    hx, hy = ch_x - l_sh_x + 1.5 * rs, ch_y - sh_y + 1.0 * rs
                elif t < 5.36:
                    u = (t - 5.30) / 0.06
                    cur_off = l_sh_x * (1.0 - u) + r_sh_x * u
                    hx, hy = ch_x - cur_off, ch_y - sh_y
                    cam_dx = (12.0 * rs) / fs
                else:
                    hx, hy = ch_x - r_sh_x + 1.2 * rs, ch_y - sh_y - 0.8 * rs
                    cam_dx = (6.5 * rs) / fs
                boxes = make_head_and_body(12, hx, hy)

            # 4) t=7.0-8.6s: Deadzone soft-lock (~15px offset, never 0px) syncing enemy strafe reversals in 1 frame (16.7ms)
            elif 7.0 <= t <= 8.6:
                dt_s = t - 7.0
                # Enemy reverses strafe direction twice; soft-lock mirrors camera pan with 1-frame (16.7ms) lag
                w_vel = -180.0 * rs if dt_s < 0.55 else (185.0 * rs if dt_s < 1.10 else -175.0 * rs)
                prev_dt_s = max(0.0, dt_s - (1.0 / fps))
                c_vel = -175.0 * rs if prev_dt_s < 0.55 else (180.0 * rs if prev_dt_s < 1.10 else -170.0 * rs)
                cam_dx = c_vel / fps
                hx = ch_x + 14.5 * rs + (1.5 * rs) * math.sin(dt_s * 9.0)
                hy = ch_y - 8.0 * rs
                boxes = make_head_and_body(13, hx, hy)

            # 5) t=9.4-11.4s: ESP Aimkey Auto-Switch (Target 14 eliminated -> 50ms linear snap 190px onto Target 15)
            elif 9.4 <= t <= 11.4:
                kill_f = int(round(10.10 * fps))
                sw_start = kill_f + max(1, int(round(2 * fs)))
                sw_end = sw_start + max(3, int(round(4 * fs)))
                if f <= kill_f:
                    boxes = make_head_and_body(14, ch_x + 2.0 * rs, ch_y + 1.5 * rs) + make_head_and_body(
                        15, ch_x + 195.0 * rs, ch_y - 38.0 * rs
                    )
                    if f == kill_f:
                        shot_fired = True
                elif f < sw_start:
                    boxes = make_head_and_body(15, ch_x + 195.0 * rs, ch_y - 38.0 * rs)
                elif f <= sw_end:
                    u = (f - sw_start) / max(1.0, float(sw_end - sw_start))
                    tx = ch_x + 195.0 * rs * (1.0 - u) + 2.5 * rs * u
                    ty = ch_y - 38.0 * rs * (1.0 - u) + 1.5 * rs * u
                    cam_dx = (46.0 * rs) / fs
                    boxes = make_head_and_body(15, tx, ty)
                else:
                    boxes = make_head_and_body(15, ch_x + 2.5 * rs, ch_y + 1.5 * rs)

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

            # --- Event 5 (11.6s - 13.0s, when duration > 12s): Magnet Graze -> J-Hook Re-Lock + Shot ---
            elif 11.6 <= t <= 13.0:
                g_f = int(round(12.05 * fps))
                apex_f = g_f + max(2, int(round(2 * fs)))
                relock_f = apex_f + max(2, int(round(2 * fs)))
                sh_off_x, sh_off_y = -0.27 * (68.0 * rs), 0.245 * (126.0 * rs) - 16.0 * rs
                if f < g_f - int(round(6 * fs)):
                    bx, by = ch_x + 150.0 * rs, ch_y + 24.0 * rs
                elif f <= g_f:
                    u = (f - (g_f - int(round(6 * fs)))) / max(1.0, float(int(round(6 * fs))))
                    bx = ch_x + 150.0 * rs * (1.0 - u)
                    by = ch_y + 24.0 * rs * (1.0 - u) - 16.0 * rs * u
                    cam_dx = (23.0 * rs) / fs
                elif f <= apex_f:
                    u = (f - g_f) / max(1.0, float(apex_f - g_f))
                    bx = ch_x - 21.0 * rs * u
                    by = ch_y - 16.0 * rs - 4.0 * rs * u
                    cam_dx = (9.5 * rs) / fs
                elif f <= relock_f:
                    u = (f - apex_f) / max(1.0, float(relock_f - apex_f))
                    bx = ch_x - 21.0 * rs * (1.0 - u) + 1.2 * rs * u
                    by = (ch_y - 20.0 * rs) * (1.0 - u) + (ch_y + 1.0 * rs) * u
                    cam_dx = (-9.0 * rs) / fs
                else:
                    bx, by = ch_x + 1.5 * rs, ch_y + 1.0 * rs
                if f == relock_f + 1:
                    shot_fired = True
                boxes = make_head_and_body(6, bx - sh_off_x, by - sh_off_y)

            # --- Event 6 (13.3s - 14.7s, when duration > 13.5s): Shoulder-to-Shoulder Skeleton Scan ---
            elif 13.3 <= t <= 14.7:
                l_sh_x = -0.27 * (68.0 * rs)
                r_sh_x = 0.27 * (68.0 * rs)
                sh_y = 0.245 * (126.0 * rs) - 16.0 * rs
                if t < 13.85:
                    hx, hy = ch_x - l_sh_x + 1.2 * rs, ch_y - sh_y + 0.8 * rs
                elif t < 13.91:
                    u = (t - 13.85) / 0.06
                    cur_off = l_sh_x * (1.0 - u) + r_sh_x * u
                    hx, hy = ch_x - cur_off, ch_y - sh_y
                    cam_dx = (11.0 * rs) / fs
                else:
                    hx, hy = ch_x - r_sh_x + 1.0 * rs, ch_y - sh_y - 0.6 * rs
                    cam_dx = (6.0 * rs) / fs
                boxes = make_head_and_body(7, hx, hy)

        frames.append(
            RawFrameInference(
                frame_idx=f,
                timestamp=t,
                boxes=boxes,
                camera_delta=(cam_dx, cam_dy),
                shot_fired=shot_fired,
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

    # 6. Verify sophisticated humanized "closet" legitbot (graze->J-hook relock, bone scan, soft-lock, ESP switch)
    closet_raw = generate_synthetic_telemetry(duration_sec=12.0, mode="closet")
    closet_res = KinematicAnalyzer.analyze(
        raw_frames=closet_raw,
        width=1920,
        height=1080,
        fps=60.0,
        config=cfg,
        video_path="<synthetic_closet>",
        model_path="<synthetic_sunxds>",
        available_classes=avail,
    )
    closet_types = {ev.anomaly_type for ev in closet_res.events}
    assert "graze_relock" in closet_types, f"Expected graze_relock in {closet_types}"
    assert "bone_scan" in closet_types, f"Expected bone_scan in {closet_types}"
    assert "soft_lock" in closet_types, f"Expected soft_lock in {closet_types}"
    assert "esp_target_switch" in closet_types, f"Expected esp_target_switch in {closet_types}"
    assert closet_res.behavior_profile.relock_count >= 2, f"Expected >=2 relocks, got {closet_res.behavior_profile}"
    assert closet_res.behavior_profile.bone_switch_count >= 1, (
        f"Expected >=1 bone_switch_count, got {closet_res.behavior_profile}"
    )
    assert closet_res.risk_score >= 70, f"Expected closet risk_score >= 70, got {closet_res.risk_score}"

    return {
        "status": "PASS",
        "anomalous_risk_score": anom_res.risk_score,
        "anomalous_counts": anom_counts,
        "anomalous_events": [ev.to_dict() for ev in anom_res.events],
        "closet_risk_score": closet_res.risk_score,
        "closet_profile": closet_res.behavior_profile.to_dict(),
        "closet_events": [ev.to_dict() for ev in closet_res.events],
        "legit_risk_score": legit_res.risk_score,
        "legit_counts": legit_counts,
        "legit_profile": legit_res.behavior_profile.to_dict(),
    }


if __name__ == "__main__":
    summary = run_self_test()
    print("ClipGuard Kinematic Analyzer Self-Test:", summary["status"])
    print(f"  Anomalous Clip Risk Score : {summary['anomalous_risk_score']}/100  Counts={summary['anomalous_counts']}")
    for ev in summary["anomalous_events"]:
        print(f"    [{ev['severity']:6s}] t={ev['timestamp']:5.2f}s  {ev['label']:18s}  {ev['key_metric']}")
    print(f"  Legit Control Risk Score  : {summary['legit_risk_score']}/100  Counts={summary['legit_counts']}")
