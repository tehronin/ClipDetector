"""Thread-safe Qt <-> MCP bridge and lock-protected TelemetrySnapshot cache.

Ensures Uvicorn HTTP worker coroutines never touch PySide6 widgets directly:
- Read-only queries (app state, clip summary, rolling live telemetry, forensic
  event windows) read from a ``threading.RLock``-protected ``TelemetrySnapshot``
  in sub-millisecond time.
- UI mutations (load clip, seek, frame-step, trim handles, presets, verdicts)
  marshal onto the Qt main thread via a queued ``Signal`` + ``Future`` and are
  awaited asynchronously without blocking either Qt or Uvicorn.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import math
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import cv2
import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, Signal, Slot

from app.config import CLIPS_DIR, CONFIG_DIR, PRESETS
from app.core.analyzer import (
    REF_DIAG_1080P,
    SEVERITY_ORANGE,
    SEVERITY_RED,
    SEVERITY_YELLOW,
    AnalysisResult,
    FlaggedEvent,
    FrameTelemetry,
)
from app.core.downloader import (
    LONG_VOD_THRESHOLD_SEC,
    RemoteClipInfo,
    UrlDownloadWorker,
    UrlProbeWorker,
    is_probable_url,
    scan_clips_folder,
)
from app.core.exporter import ExportVideoWorker, export_json_report, render_annotated_frame_bgr
from app.core.video_io import VideoMetadata

if TYPE_CHECKING:
    from app.ui.main_window import MainWindow

logger = logging.getLogger(__name__)


@dataclass
class TelemetrySnapshot:
    """Thread-safe mirror of live ClipGuard player, config, job, and telemetry state."""

    video_meta: VideoMetadata | None = None
    analysis: AnalysisResult | None = None
    playhead_s: float = 0.0
    is_playing: bool = False
    speed: float = 1.0
    zoom_factor: float = 1.0
    using_libmpv: bool = False

    show_boxes: bool = True
    show_skeleton: bool = True
    show_trail: bool = True
    show_vector: bool = True
    show_hud: bool = True

    ab_loop_enabled: bool = False
    loop_a_s: float | None = None
    loop_b_s: float | None = None

    trim_enabled: bool = False
    trim_in_s: float = 0.0
    trim_out_s: float = 0.0

    model_path: str = ""
    pose_enabled: bool = True
    use_gpu: bool = True
    preset: str = "Balanced"
    thresholds: dict[str, float] = field(default_factory=dict)
    crosshair_offset: tuple[int, int] = (0, 0)
    class_mapping: dict[str, list[int]] = field(default_factory=dict)

    job_status: str = "idle"
    job_progress_pct: int = 0
    job_message: str = ""
    updated_at: float = 0.0


def _verdict_tier_for(analysis: AnalysisResult | None) -> str:
    if analysis is None:
        return "UNANALYZED"
    combat_frames = sum(1 for f in analysis.frames if f.active_target is not None)
    score = analysis.risk_score
    if combat_frames < 8 and score == 0:
        return "NO TARGETS / NON-GAMEPLAY"
    if score >= 70:
        return "HIGH / CRITICAL"
    if score >= 40:
        return "MODERATE SUSPICION"
    if score >= 15:
        return "LOW / REVIEW CONTEXT"
    return "CLEAN"


MAX_CAPTURED_FRAMES = 16


def _prune_captures_dir(cap_dir: Path, max_keep: int = MAX_CAPTURED_FRAMES) -> None:
    """Keep only the ``max_keep`` newest ``frame_*.png`` snapshots on disk."""
    if not cap_dir.is_dir():
        return
    pngs = sorted(
        (p for p in cap_dir.glob("frame_*.png") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for stale in pngs[max(0, max_keep) :]:
        try:
            stale.unlink(missing_ok=True)
        except OSError:
            pass


def cleanup_captured_frames() -> int:
    """Delete all temporary viewport PNG snapshots in ``~/.clipguard/captures/`` on shutdown."""
    cap_dir = CONFIG_DIR / "captures"
    if not cap_dir.is_dir():
        return 0
    removed = 0
    for png in cap_dir.glob("frame_*.png"):
        try:
            png.unlink(missing_ok=True)
            removed += 1
        except OSError:
            pass
    return removed


def _serialize_frame_point(
    ft: FrameTelemetry,
    cam_delta: tuple[float, float],
    is_dup: bool,
    include_bbox: bool = False,
    compact: bool = True,
) -> dict[str, Any]:
    """Serialize one frame's telemetry, omitting null/inactive fields in compact mode to save context tokens."""
    tgt = ft.active_target
    if not compact:
        return {
            "frame_idx": int(ft.frame_idx),
            "t": round(float(ft.timestamp), 4),
            "dist_px": round(float(ft.distance_px), 2) if ft.distance_px is not None else None,
            "approach_vel_px_s": round(float(ft.approach_vel_px_s), 1),
            "vel_px_s": round(float(ft.speed_px_s), 1),
            "accel_px_s2": round(float(ft.accel_px_s2), 1),
            "jerk_px_s3": round(float(ft.jerk_px_s3), 1),
            "linearity": round(float(ft.linearity_ratio), 4) if ft.linearity_ratio is not None else None,
            "lock_frames": int(ft.lock_frames),
            "target_world_vel_px_s": round(float(ft.target_world_speed_px_s), 1),
            "cam_dx": round(float(cam_delta[0]), 2),
            "cam_dy": round(float(cam_delta[1]), 2),
            "dup_frame": bool(is_dup),
            "track_id": int(tgt.track_id) if tgt is not None else None,
            "target_class": tgt.class_name if tgt is not None else None,
            "target_conf": round(float(tgt.conf), 3) if tgt is not None else None,
            "nearest_bone": ft.nearest_bone,
            "bone_dist_px": round(float(ft.nearest_bone_dist_px), 2) if ft.nearest_bone_dist_px is not None else None,
            "shot_fired": bool(ft.shot_fired),
            "bbox": [round(float(v), 1) for v in tgt.bbox] if (include_bbox and tgt is not None) else None,
            "active_severity": ft.active_severity,
            "active_label": ft.active_label,
        }

    row: dict[str, Any] = {
        "frame_idx": int(ft.frame_idx),
        "t": round(float(ft.timestamp), 4),
        "dist_px": round(float(ft.distance_px), 2) if ft.distance_px is not None else None,
    }
    if tgt is not None:
        row["approach_vel_px_s"] = round(float(ft.approach_vel_px_s), 1)
        row["vel_px_s"] = round(float(ft.speed_px_s), 1)
        row["accel_px_s2"] = round(float(ft.accel_px_s2), 1)
        row["jerk_px_s3"] = round(float(ft.jerk_px_s3), 1)
        if ft.linearity_ratio is not None:
            row["linearity"] = round(float(ft.linearity_ratio), 4)
        if ft.lock_frames > 0:
            row["lock_frames"] = int(ft.lock_frames)
        if ft.nearest_bone is not None:
            row["nearest_bone"] = ft.nearest_bone
        if ft.nearest_bone_dist_px is not None:
            row["bone_dist_px"] = round(float(ft.nearest_bone_dist_px), 2)
        row["track_id"] = int(tgt.track_id)
        row["target_class"] = tgt.class_name
        if include_bbox:
            row["bbox"] = [round(float(v), 1) for v in tgt.bbox]
    if ft.shot_fired:
        row["shot_fired"] = True
    if abs(cam_delta[0]) >= 0.05 or abs(cam_delta[1]) >= 0.05:
        row["cam_dx"] = round(float(cam_delta[0]), 2)
        row["cam_dy"] = round(float(cam_delta[1]), 2)
    if is_dup:
        row["dup_frame"] = True
    if ft.active_severity:
        row["active_severity"] = ft.active_severity
        row["active_label"] = ft.active_label
    return row


class _MainThreadTask:
    """Envelope marshaling a callable + result Future onto the Qt GUI thread."""

    __slots__ = ("fn", "future")

    def __init__(self, fn: Callable[[], Any], future: concurrent.futures.Future[Any]) -> None:
        self.fn = fn
        self.future = future


class MCPBridge(QObject):
    """Thread-safe bridge between the embedded Streamable HTTP MCP server and ``MainWindow``."""

    _invokeRequested = Signal(object)

    def __init__(self, main_window: MainWindow) -> None:
        super().__init__(main_window)
        self._win = main_window
        self._lock = threading.RLock()
        self._snap = TelemetrySnapshot()
        self._invokeRequested.connect(self._execute_on_main_thread, Qt.ConnectionType.QueuedConnection)
        self.sync_full_snapshot()

    @Slot(object)
    def _execute_on_main_thread(self, task_obj: object) -> None:
        if not isinstance(task_obj, _MainThreadTask):
            return
        if task_obj.future.cancelled():
            return
        try:
            res = task_obj.fn()
            task_obj.future.set_result(res)
        except Exception as exc:
            task_obj.future.set_exception(exc)

    def call_on_main_thread(self, fn: Callable[[], Any], timeout: float = 15.0) -> Any:
        """Synchronously invoke ``fn`` on the Qt main thread with timeout protection."""
        if QThread.currentThread() == self.thread():
            return fn()
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._invokeRequested.emit(_MainThreadTask(fn, fut))
        return fut.result(timeout=timeout)

    async def async_on_main_thread(self, fn: Callable[[], Any], timeout: float = 15.0) -> Any:
        """Asynchronously invoke ``fn`` on the Qt main thread without blocking asyncio or Qt."""
        if QThread.currentThread() == self.thread():
            return fn()
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._invokeRequested.emit(_MainThreadTask(fn, fut))
        return await asyncio.wait_for(asyncio.wrap_future(fut), timeout=timeout)

    # -----------------------------------------------------------------------
    # Snapshot Updaters (called on Qt Main Thread)
    # -----------------------------------------------------------------------

    def sync_full_snapshot(
        self,
        job_status: str | None = None,
        job_progress_pct: int | None = None,
        job_message: str | None = None,
    ) -> None:
        """Refresh the complete ``TelemetrySnapshot`` from ``MainWindow`` on the GUI thread."""
        w = self._win
        c = w.config
        s_trim, e_trim = w._timeline.clip_range
        with self._lock:
            self._snap.video_meta = w._video_meta
            self._snap.analysis = w._analysis
            self._snap.playhead_s = w._player.current_time
            self._snap.is_playing = w._player.is_playing
            self._snap.speed = w._player._speed
            self._snap.zoom_factor = c.zoom_factor
            self._snap.using_libmpv = w._player.using_mpv

            self._snap.show_boxes = c.show_boxes
            self._snap.show_skeleton = c.show_skeleton
            self._snap.show_trail = c.show_trail
            self._snap.show_vector = c.show_vector
            self._snap.show_hud = c.show_hud

            self._snap.ab_loop_enabled = w._player.ab_loop_enabled
            self._snap.loop_a_s = w._player.loop_a
            self._snap.loop_b_s = w._player.loop_b

            self._snap.trim_enabled = w._timeline.clip_selection_enabled
            self._snap.trim_in_s = s_trim
            self._snap.trim_out_s = e_trim

            self._snap.model_path = c.model_path
            self._snap.pose_enabled = c.pose_enabled
            self._snap.use_gpu = c.use_gpu
            self._snap.preset = c.preset
            self._snap.thresholds = {
                "min_snap_vel": c.min_snap_vel,
                "min_snap_dist_px": c.min_snap_dist_px,
                "snap_hit_radius_px": c.snap_hit_radius_px,
                "lock_radius_px": c.lock_radius_px,
                "min_lock_frames": float(c.min_lock_frames),
                "linearity_thresh": c.linearity_thresh,
                "graze_band_px": c.graze_band_px,
                "relock_max_frames": float(c.relock_max_frames),
                "soft_lock_lag_ms": c.soft_lock_lag_ms,
                "target_switch_max_ms": c.target_switch_max_ms,
                "yolo_conf": c.yolo_conf,
                "yolo_iou": c.yolo_iou,
            }
            self._snap.crosshair_offset = (c.crosshair_offset_x, c.crosshair_offset_y)
            self._snap.class_mapping = c.class_mapping.to_dict()

            if job_status is not None:
                self._snap.job_status = job_status
            elif not w._is_background_busy():
                self._snap.job_status = "idle"
            if job_progress_pct is not None:
                self._snap.job_progress_pct = job_progress_pct
            if job_message is not None:
                self._snap.job_message = job_message
            self._snap.updated_at = time.time()

    def update_playhead_fast(self, playhead_s: float, is_playing: bool | None = None) -> None:
        """O(1) lock-protected playhead update called at 60 Hz during video playback."""
        with self._lock:
            self._snap.playhead_s = float(playhead_s)
            if is_playing is not None:
                self._snap.is_playing = bool(is_playing)
            self._snap.updated_at = time.time()

    def update_job_progress(self, status: str, pct: int, message: str) -> None:
        with self._lock:
            self._snap.job_status = status
            self._snap.job_progress_pct = int(pct)
            self._snap.job_message = message
            self._snap.updated_at = time.time()

    # -----------------------------------------------------------------------
    # Zero-Blocking Read Queries (Safe from Uvicorn Worker Thread)
    # -----------------------------------------------------------------------

    def read_app_state(self) -> dict[str, Any]:
        with self._lock:
            s = self._snap
            meta = s.video_meta
            res = s.analysis
            fps = meta.fps if meta is not None else 60.0
            dur = meta.duration_sec if meta is not None else 0.0
            eff_fps = round(res.effective_fps, 2) if res is not None else (round(fps, 2) if meta else 0.0)
            return {
                "clip_loaded": meta is not None,
                "clip_path": meta.path if meta is not None else None,
                "clip_filename": meta.filename if meta is not None else None,
                "width": meta.width if meta is not None else 0,
                "height": meta.height if meta is not None else 0,
                "fps": round(fps, 3) if meta is not None else 0.0,
                "eff_fps": eff_fps,
                "duplicate_frames": res.duplicate_frames if res is not None else 0,
                "duration_s": round(dur, 3),
                "frame_count": meta.frame_count if meta is not None else 0,
                "playhead_s": round(s.playhead_s, 4),
                "playhead_frame": int(round(s.playhead_s * fps)) if meta is not None else 0,
                "is_playing": s.is_playing,
                "speed": s.speed,
                "zoom": s.zoom_factor,
                "using_libmpv": s.using_libmpv,
                "overlays": {
                    "boxes": s.show_boxes,
                    "skeleton": s.show_skeleton,
                    "aim_trail": s.show_trail,
                    "target_vector": s.show_vector,
                    "live_hud": s.show_hud,
                },
                "ab_loop": {
                    "enabled": s.ab_loop_enabled,
                    "loop_a_s": round(s.loop_a_s, 3) if s.loop_a_s is not None else None,
                    "loop_b_s": round(s.loop_b_s, 3) if s.loop_b_s is not None else None,
                },
                "trim": {
                    "enabled": s.trim_enabled,
                    "trim_in_s": round(s.trim_in_s, 3),
                    "trim_out_s": round(s.trim_out_s, 3),
                    "span_s": round(max(0.0, s.trim_out_s - s.trim_in_s), 3),
                },
                "model_path": s.model_path,
                "pose_enabled": s.pose_enabled,
                "use_gpu": s.use_gpu,
                "compute_device": res.compute_device if res is not None else None,
                "preset": s.preset,
                "thresholds": dict(s.thresholds),
                "crosshair_offset": list(s.crosshair_offset),
                "class_mapping": {k: list(v) for k, v in s.class_mapping.items()},
                "analyzed": res is not None,
                "risk_score": res.risk_score if res is not None else None,
                "verdict_tier": _verdict_tier_for(res),
                "job": {
                    "status": s.job_status,
                    "progress_pct": s.job_progress_pct,
                    "message": s.job_message,
                },
            }

    def read_clip_summary(
        self,
        severity_filter: str = "ALL",
        include_false_positives: bool = True,
    ) -> dict[str, Any]:
        with self._lock:
            meta = self._snap.video_meta
            res = self._snap.analysis

        if res is None:
            return {
                "analyzed": False,
                "clip_loaded": meta is not None,
                "clip_path": meta.path if meta else None,
                "message": "No analysis telemetry available yet. Call run_analysis() first.",
            }

        flt = (severity_filter or "ALL").strip().upper()
        events_out: list[dict[str, Any]] = []
        for ev in res.events:
            if not include_false_positives and ev.status == "false_positive":
                continue
            if flt != "ALL" and ev.severity != flt:
                continue
            events_out.append(ev.to_dict())

        combat_frames = sum(1 for f in res.frames if f.active_target is not None)
        valid_dists = [f.distance_px for f in res.frames if f.distance_px is not None]
        speeds = [f.speed_px_s for f in res.frames if f.distance_px is not None]

        return {
            "analyzed": True,
            "video_path": res.video_path,
            "model_path": res.model_path,
            "width": res.width,
            "height": res.height,
            "fps": round(res.fps, 3),
            "eff_fps": round(res.effective_fps, 2),
            "duplicate_frames": res.duplicate_frames,
            "analyzed_duration_s": round(res.duration_sec, 3),
            "analyzed_start_s": round(res.clip_start_sec, 3),
            "analyzed_end_s": round(res.clip_end_sec, 3),
            "analyzed_frames": len(res.frames),
            "combat_target_frames": combat_frames,
            "risk_score": res.risk_score,
            "verdict_tier": _verdict_tier_for(res),
            "active_counts": res.counts_by_severity(include_false_positives=False),
            "total_counts": res.counts_by_severity(include_false_positives=True),
            "peak_speed_px_s": round(float(max(speeds, default=0.0)), 1),
            "min_target_dist_px": round(float(min(valid_dists, default=0.0)), 2) if valid_dists else None,
            "mean_target_dist_px": round(float(np.mean(valid_dists)), 2) if valid_dists else None,
            "compute_device": res.compute_device,
            "behavior_profile": res.behavior_profile.to_dict(),
            "events": events_out,
        }

    def read_legitbot_profile(self) -> dict[str, Any]:
        """Return clip-wide closet/humanized aimbot statistical profile & skeleton/ESP events."""
        with self._lock:
            res = self._snap.analysis
            meta = self._snap.video_meta

        if res is None:
            return {
                "analyzed": False,
                "clip_loaded": meta is not None,
                "message": "No analyzed clip in memory. Call run_analysis() first.",
            }

        closet_types = {"graze_relock", "bone_scan", "soft_lock", "esp_target_switch"}
        closet_evs = [ev.to_dict() for ev in res.events if ev.anomaly_type in closet_types]
        return {
            "analyzed": True,
            "video_path": res.video_path,
            "compute_device": res.compute_device,
            "risk_score": res.risk_score,
            "behavior_profile": res.behavior_profile.to_dict(),
            "closet_events": closet_evs,
        }

    def _busy_response(self, attempted_action: str) -> dict[str, Any]:
        """Structured non-throwing busy response when a background QThread job is active."""
        state = self.read_app_state()
        return {
            "ok": False,
            "status": "busy",
            "attempted_action": attempted_action,
            "job": state["job"],
            "message": (
                f"Cannot execute '{attempted_action}' while background job is active "
                f"({state['job']['status']}: {state['job']['message']}). "
                "Poll get_app_state() until job.status == 'idle' or call cancel_job()."
            ),
        }

    def read_live_telemetry(
        self,
        window_s: float = 2.0,
        center_time_s: float | None = None,
        stride: int = 1,
        max_frames: int = 120,
        include_bbox: bool = False,
    ) -> dict[str, Any]:
        with self._lock:
            res = self._snap.analysis
            playhead_s = self._snap.playhead_s

        if res is None or not res.frames:
            return {
                "analyzed": False,
                "playhead_s": round(playhead_s, 4),
                "frames": [],
                "message": "Clip has not been analyzed yet. Call run_analysis() first.",
            }

        center_t = float(playhead_s if center_time_s is None else center_time_s)
        half_w = max(0.05, min(15.0, float(window_s) * 0.5))
        t_min = max(0.0, center_t - half_w)
        t_max = center_t + half_w

        raw_by_idx = {rf.frame_idx: rf for rf in res.raw_frames}
        matched = [ft for ft in res.frames if t_min <= ft.timestamp <= t_max]
        eff_stride = max(1, int(stride))
        if eff_stride > 1:
            matched = matched[::eff_stride]
        if max_frames > 0 and len(matched) > max_frames:
            auto_step = max(1, math.ceil(len(matched) / float(max_frames)))
            matched = matched[::auto_step]
            eff_stride *= auto_step

        series = []
        for ft in matched:
            rf = raw_by_idx.get(ft.frame_idx)
            cam = rf.camera_delta if rf is not None else (0.0, 0.0)
            dup = rf.is_duplicate if rf is not None else False
            series.append(_serialize_frame_point(ft, cam, dup, include_bbox=include_bbox, compact=True))

        return {
            "analyzed": True,
            "center_time_s": round(center_t, 4),
            "window_start_s": round(t_min, 4),
            "window_end_s": round(t_max, 4),
            "effective_stride": eff_stride,
            "frame_count": len(series),
            "eff_fps": round(res.effective_fps, 2),
            "frames": series,
        }

    def read_event_window(
        self,
        event_id: str,
        pre_s: float = 1.0,
        post_s: float = 0.5,
        stride: int = 1,
        max_frames: int = 90,
        include_bbox: bool = False,
    ) -> dict[str, Any]:
        """Extract raw per-frame kinematics + human-vs-aimbot forensic diagnostics around ``event_id``."""
        with self._lock:
            res = self._snap.analysis

        if res is None or not res.frames:
            raise RuntimeError("No analyzed clip in memory. Call run_analysis() first.")

        target_ev = next((e for e in res.events if e.event_id == event_id), None)
        if target_ev is None:
            available_ids = [e.event_id for e in res.events]
            raise ValueError(f"Event '{event_id}' not found. Available event_ids: {available_ids}")

        pre_s = max(0.1, min(5.0, float(pre_s)))
        post_s = max(0.1, min(5.0, float(post_s)))
        t_start = max(0.0, target_ev.timestamp - pre_s)
        t_end = target_ev.timestamp + post_s

        raw_by_idx = {rf.frame_idx: rf for rf in res.raw_frames}
        win_frames = [ft for ft in res.frames if t_start <= ft.timestamp <= t_end]

        res_scale = max(0.35, math.hypot(res.width, res.height) / REF_DIAG_1080P)

        # Compute detailed forensic indicators around peak_frame on full un-strided resolution
        peak_pos = next((i for i, f in enumerate(win_frames) if f.frame_idx >= target_ev.peak_frame), len(win_frames) // 2)
        bout_slice = win_frames[max(0, peak_pos - 8) : peak_pos + 1]
        post_slice = win_frames[peak_pos : min(len(win_frames), peak_pos + 6)]

        peak_app_vel = max((f.approach_vel_px_s for f in bout_slice), default=0.0)
        peak_spd_2d = max((f.speed_px_s for f in bout_slice), default=0.0)
        pre_dists = [f.distance_px for f in bout_slice[:-1] if f.distance_px is not None]
        pre_dist = max(pre_dists, default=0.0)
        hit_dist = win_frames[peak_pos].distance_px if (0 <= peak_pos < len(win_frames)) else None
        post_spd = (
            win_frames[peak_pos + 1].speed_px_s
            if (peak_pos + 1 < len(win_frames))
            else (win_frames[peak_pos].speed_px_s if win_frames else 0.0)
        )
        decel_drop_ratio = post_spd / max(peak_spd_2d, 1.0)

        signed_overshoot_px = 0.0
        if len(bout_slice) >= 2 and bout_slice[0].active_target is not None:
            f0 = bout_slice[0]
            vx0 = f0.active_target.center[0] - f0.crosshair[0]  # type: ignore[union-attr]
            vy0 = f0.active_target.center[1] - f0.crosshair[1]  # type: ignore[union-attr]
            norm0 = math.hypot(vx0, vy0)
            if norm0 > 2.0:
                ux, uy = vx0 / norm0, vy0 / norm0
                min_proj = 0.0
                for fk in post_slice:
                    if fk.active_target is None:
                        continue
                    rx = fk.active_target.center[0] - fk.crosshair[0]
                    ry = fk.active_target.center[1] - fk.crosshair[1]
                    proj = rx * ux + ry * uy
                    if proj < min_proj:
                        min_proj = proj
                signed_overshoot_px = abs(min_proj) / res_scale if min_proj < 0.0 else 0.0

        dup_in_win = sum(
            1 for ft in win_frames if (ft.frame_idx in raw_by_idx and raw_by_idx[ft.frame_idx].is_duplicate)
        )
        max_lock = max((f.lock_frames for f in win_frames), default=0)
        lin_vals = [f.linearity_ratio for f in bout_slice if f.linearity_ratio is not None]
        peak_lin = max(lin_vals, default=None)

        hints: list[str] = []
        if signed_overshoot_px >= 4.5:
            hints.append(
                f"Detected {signed_overshoot_px:.1f} px post-arrival overshoot (characteristic of human wrist inertia)."
            )
        else:
            hints.append("Zero post-arrival overshoot (<4.5 px) after target entry.")
        if peak_spd_2d > 1500.0 * res_scale and decel_drop_ratio < 0.06:
            hints.append(
                f"Instant brake: post-hit speed dropped to {decel_drop_ratio * 100:.1f}% of peak flick speed in 1 frame."
            )
        if peak_lin is not None and peak_lin >= 0.985:
            hints.append(f"Highly collinear approach path (linearity={peak_lin:.4f}).")
        if dup_in_win > 0:
            hints.append(f"Window contains {dup_in_win} repeated encoder frame(s) (OBS/YouTube frame duplication).")

        # Apply stride / max_frames while ALWAYS preserving full-rate frames in [peak_pos - 4 .. peak_pos + 4]
        eff_stride = max(1, int(stride))
        if max_frames > 0 and (len(win_frames) // eff_stride) > max_frames:
            eff_stride = max(eff_stride, math.ceil(len(win_frames) / float(max_frames)))

        selected_frames: list[FrameTelemetry] = []
        for idx_w, ft in enumerate(win_frames):
            near_peak = abs(idx_w - peak_pos) <= 4
            if near_peak or (idx_w % eff_stride == 0):
                selected_frames.append(ft)

        trace = [
            _serialize_frame_point(
                ft,
                raw_by_idx[ft.frame_idx].camera_delta if ft.frame_idx in raw_by_idx else (0.0, 0.0),
                raw_by_idx[ft.frame_idx].is_duplicate if ft.frame_idx in raw_by_idx else False,
                include_bbox=include_bbox,
                compact=True,
            )
            for ft in selected_frames
        ]

        return {
            "event": target_ev.to_dict(),
            "window_start_s": round(t_start, 4),
            "window_end_s": round(t_end, 4),
            "effective_stride": eff_stride,
            "frame_count": len(trace),
            "forensics_1080p_norm": {
                "pre_arrival_dist_px": round(pre_dist / res_scale, 2),
                "arrival_dist_px": round(hit_dist / res_scale, 2) if hit_dist is not None else None,
                "peak_approach_vel_px_s": round(peak_app_vel / res_scale, 1),
                "peak_speed_2d_px_s": round(peak_spd_2d / res_scale, 1),
                "post_arrival_speed_px_s": round(post_spd / res_scale, 1),
                "deceleration_drop_ratio": round(decel_drop_ratio, 4),
                "signed_overshoot_px": round(signed_overshoot_px, 2),
                "overshoot_detected": signed_overshoot_px >= 4.5,
                "peak_linearity_ratio": round(peak_lin, 4) if peak_lin is not None else None,
                "max_lock_frames_in_window": int(max_lock),
                "duplicate_frames_in_window": int(dup_in_win),
                "diagnostic_hints": hints,
            },
            "frames": trace,
        }

    def list_clips_library(self) -> dict[str, Any]:
        items = scan_clips_folder(CLIPS_DIR)
        return {
            "clips_dir": str(CLIPS_DIR.resolve()),
            "count": len(items),
            "clips": [
                {
                    "filename": item.path.name,
                    "path": str(item.path),
                    "title": item.title,
                    "uploader": item.uploader,
                    "platform": item.platform,
                    "webpage_url": item.webpage_url,
                    "width": item.width,
                    "height": item.height,
                    "fps": round(item.fps, 2),
                    "duration_s": round(item.duration_sec, 2),
                    "size_mb": round(item.size_mb, 2),
                    "analyzed": item.analyzed,
                    "risk_score": item.risk_score if item.analyzed else None,
                    "counts": {
                        SEVERITY_RED: item.red_count,
                        SEVERITY_ORANGE: item.orange_count,
                        SEVERITY_YELLOW: item.yellow_count,
                    }
                    if item.analyzed
                    else None,
                }
                for item in items
            ],
        }

    # -----------------------------------------------------------------------
    # Async Control & Analysis Operations
    # -----------------------------------------------------------------------

    async def load_clip_async(self, path_or_name: str) -> dict[str, Any]:
        cand = Path(path_or_name)
        if not cand.exists():
            in_clips = CLIPS_DIR / path_or_name
            if in_clips.exists():
                cand = in_clips
            else:
                raise FileNotFoundError(f"Video clip not found: {path_or_name}")
        resolved = cand.resolve()

        def _do_load() -> dict[str, Any]:
            if self._win._is_background_busy():
                return self._busy_response("load_clip")
            self._win._load_video_file(resolved)
            self.sync_full_snapshot()
            return self.read_app_state()

        return await self.async_on_main_thread(_do_load, timeout=20.0)

    async def load_synthetic_demo_async(self) -> dict[str, Any]:
        def _do_demo() -> dict[str, Any]:
            if self._win._is_background_busy():
                return self._busy_response("load_synthetic_demo")
            self._win._on_load_synthetic_demo()
            self.sync_full_snapshot()
            return self.read_clip_summary()

        return await self.async_on_main_thread(_do_demo, timeout=45.0)

    async def set_trim_range_async(
        self,
        start_s: float | None = None,
        end_s: float | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        def _do_trim() -> dict[str, Any]:
            if self._win._is_background_busy():
                return self._busy_response("set_trim_range")
            meta = self._win._video_meta
            if meta is None:
                raise RuntimeError("No video clip is loaded.")
            cur_s, cur_e = self._win._timeline.clip_range
            s = float(cur_s if start_s is None else start_s)
            e = float((meta.duration_sec if cur_e <= 0 else cur_e) if end_s is None else end_s)
            self._win._set_clip_selection_state(s, e, enabled=bool(enabled))
            if enabled:
                self._win._player.seek(self._win._timeline.clip_range[0])
            self.sync_full_snapshot()
            return self.read_app_state()["trim"]

        return await self.async_on_main_thread(_do_trim)

    async def control_playback_async(
        self,
        action: str,
        value: float | None = None,
        loop_a_s: float | None = None,
        loop_b_s: float | None = None,
    ) -> dict[str, Any]:
        act = (action or "").strip().lower()

        def _do_ctrl() -> dict[str, Any]:
            w = self._win
            if w._video_meta is None:
                raise RuntimeError("No video clip is loaded.")
            if act == "play":
                w._player.play()
            elif act == "pause":
                w._player.pause()
            elif act in ("toggle", "play_pause"):
                w._player.toggle_play_pause()
            elif act == "seek":
                if value is None:
                    raise ValueError("'seek' requires numeric 'value' (timestamp in seconds).")
                w._player.seek(float(value))
            elif act in ("step_frame", "step"):
                delta = int(round(value)) if value is not None else 1
                w._player.step_frames(delta)
            elif act == "set_speed":
                if value is None:
                    raise ValueError("'set_speed' requires numeric 'value' (e.g. 0.25, 0.5, 1.0, 2.0).")
                w._set_playback_speed(float(value))
            elif act == "set_zoom":
                zf = float(value) if value is not None else 1.0
                w._on_zoom_selected(zf)
                for btn in w._zoom_group.buttons():
                    if btn.text() == f"{zf:g}x":
                        btn.setChecked(True)
            elif act == "loop_ab":
                if loop_a_s is not None:
                    w._player.set_loop_point_a(float(loop_a_s))
                if loop_b_s is not None:
                    w._player.set_loop_point_b(float(loop_b_s))
                enable_flag = True if value is None else bool(value)
                w._on_toggle_ab_loop(enable_flag)
            elif act == "clear_loop":
                w._player.clear_ab_loop()
                w._btn_ab_loop.setChecked(False)
                w._timeline.set_ab_loop(None, None, False)
            elif act == "jump_next_flag":
                w._jump_relative_flag(1)
            elif act == "jump_prev_flag":
                w._jump_relative_flag(-1)
            else:
                raise ValueError(
                    f"Unsupported playback action '{action}'. Valid: play, pause, toggle, seek, "
                    "step_frame, set_speed, set_zoom, loop_ab, clear_loop, jump_next_flag, jump_prev_flag."
                )
            self.sync_full_snapshot()
            return self.read_app_state()

        return await self.async_on_main_thread(_do_ctrl)

    async def configure_detector_async(
        self,
        preset: str | None = None,
        thresholds: dict[str, float] | None = None,
        crosshair_offset_x: int | None = None,
        crosshair_offset_y: int | None = None,
        overlays: dict[str, bool] | None = None,
        pose_enabled: bool | None = None,
        use_gpu: bool | None = None,
    ) -> dict[str, Any]:
        def _do_cfg() -> dict[str, Any]:
            w = self._win
            if w._is_background_busy():
                return self._busy_response("configure_detector")
            c = w.config
            if preset is not None:
                if preset not in PRESETS:
                    raise ValueError(f"Unknown preset '{preset}'. Valid presets: {list(PRESETS.keys())}")
                c.apply_preset(preset)
                w._cmb_preset.blockSignals(True)
                w._cmb_preset.setCurrentText(preset)
                w._cmb_preset.blockSignals(False)

            if thresholds:
                custom_changed = False
                for k, v in thresholds.items():
                    if k in (
                        "min_snap_vel",
                        "min_snap_dist_px",
                        "snap_hit_radius_px",
                        "lock_radius_px",
                        "linearity_thresh",
                        "graze_band_px",
                        "soft_lock_lag_ms",
                        "target_switch_max_ms",
                        "yolo_conf",
                        "yolo_iou",
                    ):
                        setattr(c, k, float(v))
                        if k != "yolo_conf" and k != "yolo_iou":
                            custom_changed = True
                    elif k == "min_lock_frames":
                        c.min_lock_frames = max(3, int(round(float(v))))
                        custom_changed = True
                    elif k == "relock_max_frames":
                        c.relock_max_frames = max(2, int(round(float(v))))
                        custom_changed = True
                if custom_changed and preset is None:
                    c.preset = "Custom"
                    w._cmb_preset.blockSignals(True)
                    w._cmb_preset.setCurrentText("Custom")
                    w._cmb_preset.blockSignals(False)

            if crosshair_offset_x is not None:
                c.crosshair_offset_x = int(crosshair_offset_x)
            if crosshair_offset_y is not None:
                c.crosshair_offset_y = int(crosshair_offset_y)
            if pose_enabled is not None:
                c.pose_enabled = bool(pose_enabled)
            if use_gpu is not None:
                c.use_gpu = bool(use_gpu)

            if overlays:
                if "boxes" in overlays:
                    c.show_boxes = bool(overlays["boxes"])
                    w._chk_boxes.setChecked(c.show_boxes)
                if "skeleton" in overlays:
                    c.show_skeleton = bool(overlays["skeleton"])
                    w._chk_skeleton.setChecked(c.show_skeleton)
                if "aim_trail" in overlays:
                    c.show_trail = bool(overlays["aim_trail"])
                    w._chk_trail.setChecked(c.show_trail)
                if "target_vector" in overlays:
                    c.show_vector = bool(overlays["target_vector"])
                    w._chk_vector.setChecked(c.show_vector)
                if "live_hud" in overlays:
                    c.show_hud = bool(overlays["live_hud"])
                    w._chk_hud.setChecked(c.show_hud)

            c.save()
            w._sync_overlay_preferences()
            w._rescore_cached_telemetry_if_available()
            self.sync_full_snapshot()
            return self.read_app_state()

        return await self.async_on_main_thread(_do_cfg)

    async def run_analysis_async(
        self,
        preset: str | None = None,
        thresholds: dict[str, float] | None = None,
        force_reanalyze: bool = False,
        wait: bool = True,
        timeout: float = 600.0,
    ) -> dict[str, Any]:
        """Trigger ``AnalysisWorker`` on the active clip/trim window and await completion."""
        busy_now = await self.async_on_main_thread(
            lambda: self._busy_response("run_analysis") if self._win._is_background_busy() else None
        )
        if busy_now is not None:
            return busy_now

        if preset is not None or thresholds is not None:
            cfg_res = await self.configure_detector_async(preset=preset, thresholds=thresholds)
            if cfg_res.get("status") == "busy":
                return cfg_res

        done_fut: concurrent.futures.Future[dict[str, Any]] = concurrent.futures.Future()

        def _launch() -> bool:
            w = self._win
            if w._video_meta is None:
                raise RuntimeError("No video clip is loaded. Call load_clip() or fetch_url() first.")
            if w._is_background_busy():
                done_fut.set_result(self._busy_response("run_analysis"))
                return False

            # Fast-path: if raw_frames are already cached in memory for this exact video + yolo_conf
            # and cover the requested trim range, re-score in memory in <10 ms without re-running YOLO
            if (
                not force_reanalyze
                and w._analysis is not None
                and w._analysis.raw_frames
                and Path(w._analysis.video_path).resolve() == Path(w._video_meta.path).resolve()
                and abs(w._analysis.yolo_conf - w.config.yolo_conf) <= 1e-3
            ):
                active_trim = w._active_clip_range_for_analysis()
                c_start = w._analysis.raw_frames[0].frame_idx
                c_end = w._analysis.raw_frames[-1].frame_idx
                max_vf = max(0, w._video_meta.frame_count - 1)
                req_s = 0 if active_trim is None else max(0, int(round(active_trim[0] * w._video_meta.fps)))
                req_e = max_vf if active_trim is None else min(max_vf, int(round(active_trim[1] * w._video_meta.fps)))
                if req_s >= c_start and req_e <= c_end:
                    sliced_raw = [rf for rf in w._analysis.raw_frames if req_s <= rf.frame_idx <= req_e]
                    if sliced_raw:
                        from app.core.analyzer import KinematicAnalyzer

                        rescored = KinematicAnalyzer.analyze(
                            raw_frames=sliced_raw,
                            width=w._video_meta.width,
                            height=w._video_meta.height,
                            fps=w._video_meta.fps,
                            config=w.config,
                            video_path=w._video_meta.path,
                            model_path=w._analysis.model_path or w.config.model_path,
                            available_classes=w._analysis.available_classes,
                            previous_events=w._analysis.events,
                        )
                        w._apply_analysis_result(rescored)
                        self.sync_full_snapshot(job_status="idle")
                        done_fut.set_result(self.read_clip_summary())
                        return False

            w._start_analysis(force_reanalyze=bool(force_reanalyze), show_error_dialog=False)
            self.sync_full_snapshot(job_status="analyzing")
            worker = w._worker
            if worker is None:
                raise RuntimeError("AnalysisWorker failed to initialize.")

            if not wait:
                done_fut.set_result(self.read_app_state())
                return False

            def _on_ok(_res: object) -> None:
                if not done_fut.done():
                    self.sync_full_snapshot(job_status="idle")
                    done_fut.set_result(self.read_clip_summary())

            def _on_err(err: str) -> None:
                if not done_fut.done():
                    self.sync_full_snapshot(job_status="idle")
                    done_fut.set_exception(RuntimeError(f"Analysis failed: {err}"))

            def _on_cancel() -> None:
                if not done_fut.done():
                    self.sync_full_snapshot(job_status="idle")
                    done_fut.set_result({"status": "cancelled", **self.read_app_state()})

            worker.analysisFinished.connect(_on_ok)
            worker.analysisFailed.connect(_on_err)
            worker.analysisCancelled.connect(_on_cancel)
            return True

        await self.async_on_main_thread(_launch)
        return await asyncio.wait_for(asyncio.wrap_future(done_fut), timeout=timeout)

    async def probe_url_async(self, url: str, timeout: float = 45.0) -> dict[str, Any]:
        """Probe a YouTube/Twitch/Medal URL and return metadata + storyboard gameplay windows."""
        if not is_probable_url(url):
            raise ValueError(f"Invalid HTTP(S) URL: {url}")

        probe_fut: concurrent.futures.Future[RemoteClipInfo] = concurrent.futures.Future()
        holder: dict[str, Any] = {}

        def _start_probe() -> None:
            pw = UrlProbeWorker(url)
            holder["worker"] = pw
            pw.probeFinished.connect(lambda info: probe_fut.set_result(info) if not probe_fut.done() else None)
            pw.probeFailed.connect(
                lambda err: probe_fut.set_exception(RuntimeError(err)) if not probe_fut.done() else None
            )
            pw.start()

        await self.async_on_main_thread(_start_probe)
        info = await asyncio.wait_for(asyncio.wrap_future(probe_fut), timeout=timeout)

        tiles_summary = [
            {
                "timestamp_s": round(t.timestamp_sec, 1),
                "is_gameplay": t.is_gameplay,
                "label": t.label,
            }
            for t in (info.storyboard_tiles or [])
        ]
        return {
            "url": info.url,
            "webpage_url": info.webpage_url,
            "platform": info.platform,
            "video_id": info.video_id,
            "title": info.title,
            "uploader": info.uploader,
            "duration_s": round(info.duration_sec, 2),
            "url_timestamp_s": info.url_timestamp_sec,
            "gameplay_ratio": round(info.gameplay_ratio, 3),
            "suggested_gameplay_start_s": round(info.suggested_gameplay_start_sec, 1)
            if info.suggested_gameplay_start_sec is not None
            else None,
            "storyboard_samples": tiles_summary,
        }

    async def fetch_url_async(
        self,
        url: str,
        quality: str = "720p60",
        start_s: float | None = None,
        end_s: float | None = None,
        auto_slice_long_vod: bool = True,
        auto_load: bool = True,
        timeout: float = 300.0,
    ) -> dict[str, Any]:
        """Download a clip via ``yt-dlp`` (without modal popups) and load it into ``MainWindow``."""
        if not is_probable_url(url):
            raise ValueError(f"Invalid HTTP(S) URL: {url}")

        qual = "1080p60" if "1080" in str(quality) else "720p60"
        busy_now = await self.async_on_main_thread(
            lambda: self._busy_response("fetch_url") if self._win._is_background_busy() else None
        )
        if busy_now is not None:
            return busy_now

        probe_fut: concurrent.futures.Future[RemoteClipInfo] = concurrent.futures.Future()
        holder: dict[str, Any] = {}

        def _start_probe() -> None:
            self._win._set_busy_ui(True, "MCP probing stream URL...")
            self._win._progress.setRange(0, 0)
            self.update_job_progress("probing", 0, "Inspecting stream URL...")
            pw = UrlProbeWorker(url)
            holder["probe"] = pw
            pw.probeFinished.connect(lambda info: probe_fut.set_result(info) if not probe_fut.done() else None)
            pw.probeFailed.connect(
                lambda err: probe_fut.set_exception(RuntimeError(err)) if not probe_fut.done() else None
            )
            pw.start()

        await self.async_on_main_thread(_start_probe)
        try:
            info = await asyncio.wait_for(asyncio.wrap_future(probe_fut), timeout=45.0)
        except Exception:
            await self.async_on_main_thread(
                lambda: (self._win._progress.setRange(0, 100), self._win._set_busy_ui(False, "URL probe failed."))
            )
            raise

        clip_range: tuple[float, float] | None = None
        if start_s is not None or end_s is not None:
            s_val = max(0.0, float(start_s or 0.0))
            e_val = float(end_s) if end_s is not None else min(info.duration_sec or (s_val + 30.0), s_val + 30.0)
            if e_val <= s_val + 1.0:
                raise ValueError("end_s must be at least 2 seconds greater than start_s.")
            clip_range = (s_val, e_val)
        elif auto_slice_long_vod and info.duration_sec > LONG_VOD_THRESHOLD_SEC:
            # Automatically pick best 30s gameplay slice on >3m VODs so unattended MCP calls never block on a dialog
            base_s = (
                info.url_timestamp_sec
                if info.url_timestamp_sec is not None
                else (info.suggested_gameplay_start_sec or 0.0)
            )
            base_s = max(0.0, min(max(0.0, info.duration_sec - 5.0), base_s))
            clip_range = (base_s, min(info.duration_sec, base_s + 30.0))

        dl_fut: concurrent.futures.Future[str] = concurrent.futures.Future()

        def _start_dl() -> None:
            self._win._progress.setRange(0, 100)
            self._win._set_busy_ui(True, f"MCP downloading {info.platform} ({qual})...")
            self.update_job_progress("downloading", 2, f"Downloading {info.platform} ({qual})...")
            dw = UrlDownloadWorker(clip_info=info, quality=qual, clips_dir=CLIPS_DIR, clip_range=clip_range)
            self._win._download_worker = dw
            dw.progressChanged.connect(self._win._on_worker_progress)
            dw.downloadFinished.connect(lambda p: dl_fut.set_result(p) if not dl_fut.done() else None)
            dw.downloadFailed.connect(
                lambda e: dl_fut.set_exception(RuntimeError(e)) if not dl_fut.done() else None
            )
            dw.downloadCancelled.connect(
                lambda: dl_fut.set_exception(RuntimeError("Download cancelled")) if not dl_fut.done() else None
            )
            dw.start()

        await self.async_on_main_thread(_start_dl)
        try:
            local_path_str = await asyncio.wait_for(asyncio.wrap_future(dl_fut), timeout=timeout)
        except Exception:
            await self.async_on_main_thread(lambda: self._win._set_busy_ui(False, "Download stopped."))
            self.sync_full_snapshot(job_status="idle")
            raise

        def _finish_load() -> dict[str, Any]:
            self._win._set_busy_ui(False, "Clip downloaded via MCP.")
            self._win._sync_clips_folder_state()
            lp = Path(local_path_str)
            if auto_load and lp.exists():
                self._win._load_video_file(lp)
            self.sync_full_snapshot(job_status="idle")
            return {
                "downloaded_path": str(lp.resolve()),
                "filename": lp.name,
                "platform": info.platform,
                "title": info.title,
                "uploader": info.uploader,
                "quality": qual,
                "sliced_range_s": list(clip_range) if clip_range else None,
                "gameplay_ratio": round(info.gameplay_ratio, 3),
                "loaded_in_player": bool(auto_load),
                "app_state": self.read_app_state(),
            }

        return await self.async_on_main_thread(_finish_load)

    async def set_event_verdict_async(
        self,
        event_id: str,
        verdict: str,
        note: str = "",
        focus_in_player: bool = False,
    ) -> dict[str, Any]:
        norm_v = (verdict or "").strip().lower()
        aliases = {
            "confirmed": "confirmed",
            "confirm": "confirmed",
            "cheat": "confirmed",
            "false_positive": "false_positive",
            "fp": "false_positive",
            "legit": "false_positive",
            "unreviewed": "unreviewed",
            "reset": "unreviewed",
        }
        if norm_v not in aliases:
            raise ValueError(
                f"Invalid verdict '{verdict}'. Expected 'confirmed', 'false_positive', or 'unreviewed'."
            )
        mapped_status = aliases[norm_v]

        def _do_verdict() -> dict[str, Any]:
            w = self._win
            if w._is_background_busy():
                return self._busy_response("set_event_verdict")
            if w._analysis is None:
                raise RuntimeError("No analyzed clip is active.")
            ev = next((e for e in w._analysis.events if e.event_id == event_id), None)
            if ev is None:
                raise ValueError(f"Event '{event_id}' not found.")

            ev.status = mapped_status
            if note is not None:
                ev.note = str(note).strip()

            w._selected_event = ev
            w._after_review_mutation()
            if focus_in_player:
                w._focus_and_seek_event(ev)
            self.sync_full_snapshot()
            return {
                "updated_event": ev.to_dict(),
                "new_risk_score": w._analysis.risk_score,
                "verdict_tier": _verdict_tier_for(w._analysis),
                "active_counts": w._analysis.counts_by_severity(include_false_positives=False),
            }

        return await self.async_on_main_thread(_do_verdict)

    async def cancel_job_async(self) -> dict[str, Any]:
        def _do_cancel() -> dict[str, Any]:
            self._win._on_cancel_background_job()
            self.sync_full_snapshot()
            return self.read_app_state()["job"]

        return await self.async_on_main_thread(_do_cancel)

    async def export_report_async(
        self,
        fmt: str = "json",
        output_path: str | None = None,
        highlights_only: bool = True,
        include_frame_telemetry: bool = False,
    ) -> dict[str, Any]:
        kind = (fmt or "json").strip().lower()
        with self._lock:
            res = self._snap.analysis
            cfg = self._win.config

        if res is None:
            raise RuntimeError("No analysis result available to export. Call run_analysis() first.")

        out_dir = CONFIG_DIR / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = Path(res.video_path).stem if res.video_path else "clipguard"

        if kind == "json":
            target = Path(output_path) if output_path else (out_dir / f"{stem}_report.json")
            saved = export_json_report(res, cfg, target, include_frame_telemetry=include_frame_telemetry)
            return {
                "format": "json",
                "output_path": str(saved.resolve()),
                "size_bytes": saved.stat().st_size,
                "risk_score": res.risk_score,
            }

        if kind == "mp4":
            busy_now = await self.async_on_main_thread(
                lambda: self._busy_response("export_report") if self._win._is_background_busy() else None
            )
            if busy_now is not None:
                return busy_now
            tag = "highlights" if highlights_only else "full"
            target = Path(output_path) if output_path else (out_dir / f"{stem}_{tag}.mp4")
            ew = ExportVideoWorker(result=res, config=cfg, output_path=target, highlights_only=highlights_only)
            await asyncio.to_thread(ew.run)
            if not target.exists():
                raise RuntimeError("MP4 export did not produce an output file.")
            return {
                "format": "mp4",
                "output_path": str(target.resolve()),
                "size_bytes": target.stat().st_size,
                "highlights_only": highlights_only,
            }

        raise ValueError(f"Unsupported export format '{fmt}'. Expected 'json' or 'mp4'.")

    async def capture_viewport_frame_async(
        self,
        at_time_s: float | None = None,
        overlay: bool = True,
        zoom: float | None = None,
        sync_playhead: bool = False,
    ) -> dict[str, Any]:
        """Render an annotated (or clean) PNG snapshot of the viewport at ``at_time_s``."""
        if sync_playhead and at_time_s is not None:
            await self.control_playback_async("seek", value=float(at_time_s))

        with self._lock:
            meta = self._snap.video_meta
            res = self._snap.analysis
            t_sec = float(self._snap.playhead_s if at_time_s is None else at_time_s)
            zf = float(self._snap.zoom_factor if zoom is None else zoom)
            show_boxes = self._snap.show_boxes
            show_skeleton = self._snap.show_skeleton
            show_trail = self._snap.show_trail
            show_vector = self._snap.show_vector
            show_hud = self._snap.show_hud
            ch_off = self._snap.crosshair_offset

        if meta is None or not Path(meta.path).exists():
            raise RuntimeError("No video clip is loaded in ClipGuard.")

        def _render_png() -> dict[str, Any]:
            clamped_t = max(0.0, min(meta.duration_sec, t_sec))
            f_idx = max(0, min(max(0, meta.frame_count - 1), int(round(clamped_t * meta.fps))))

            cap = cv2.VideoCapture(meta.path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open video file: {meta.path}")
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(f_idx))
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    raise RuntimeError(f"Could not decode frame {f_idx} at t={clamped_t:.2f}s")
            finally:
                cap.release()

            h, w = frame_bgr.shape[:2]
            ch_x = w * 0.5 + float(ch_off[0])
            ch_y = h * 0.5 + float(ch_off[1])
            ft = res.frame_at(f_idx) if res is not None else None
            if ft is not None:
                ch_x, ch_y = ft.crosshair

            if overlay and ft is not None and res is not None:
                trail = res.trail_ending_at(f_idx, window=16)
                canvas = render_annotated_frame_bgr(
                    frame_bgr=frame_bgr,
                    ft=ft,
                    trail_frames=trail,
                    risk_score=res.risk_score,
                    show_boxes=show_boxes,
                    show_skeleton=show_skeleton,
                    show_trail=show_trail,
                    show_vector=show_vector,
                    show_hud=show_hud,
                )
            else:
                canvas = frame_bgr

            # Apply requested center zoom crop around calibrated crosshair
            eff_zoom = max(1.0, min(6.0, zf))
            if eff_zoom > 1.02:
                crop_w = max(32, int(round(w / eff_zoom)))
                crop_h = max(32, int(round(h / eff_zoom)))
                x0 = max(0, min(w - crop_w, int(round(ch_x - crop_w * 0.5))))
                y0 = max(0, min(h - crop_h, int(round(ch_y - crop_h * 0.5))))
                cropped = canvas[y0 : y0 + crop_h, x0 : x0 + crop_w]
                canvas = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

            cap_dir = CONFIG_DIR / "captures"
            cap_dir.mkdir(parents=True, exist_ok=True)
            out_png = cap_dir / f"frame_{Path(meta.filename).stem}_f{f_idx}_{int(time.time() * 1000) % 100000}.png"
            cv2.imwrite(str(out_png), canvas)
            _prune_captures_dir(cap_dir, max_keep=MAX_CAPTURED_FRAMES)

            return {
                "path": str(out_png.resolve()),
                "timestamp_s": round(clamped_t, 4),
                "frame_idx": int(f_idx),
                "width": int(w),
                "height": int(h),
                "zoom": round(eff_zoom, 2),
                "overlay_rendered": bool(overlay and ft is not None),
                "telemetry": _serialize_frame_point(ft, (0.0, 0.0), False, include_bbox=True, compact=True)
                if ft is not None
                else None,
            }

        return await asyncio.to_thread(_render_png)
