"""JSON forensic report export and annotated highlight MP4 clip renderer.

Uses OpenCV for frame-accurate overlay rendering and automatically transcodes to
H.264 (``yuv420p``) via FFmpeg when ``ffmpeg`` is available on Windows ``PATH``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from app.config import AppConfig
from app.core.analyzer import (
    SEVERITY_ORANGE,
    SEVERITY_RED,
    SEVERITY_YELLOW,
    AnalysisResult,
    FrameTelemetry,
)
from app.core.detector import SKELETON_EDGES

logger = logging.getLogger(__name__)

# BGR colors for OpenCV drawing
BGR_RED = (80, 55, 255)
BGR_ORANGE = (35, 155, 255)
BGR_YELLOW = (85, 215, 255)
BGR_CYAN = (245, 215, 55)
BGR_GREEN = (120, 230, 80)
BGR_PANEL = (20, 22, 28)
BGR_TEXT = (238, 242, 248)


def _severity_bgr(severity: str | None) -> tuple[int, int, int]:
    if severity == SEVERITY_RED:
        return BGR_RED
    if severity == SEVERITY_ORANGE:
        return BGR_ORANGE
    if severity == SEVERITY_YELLOW:
        return BGR_YELLOW
    return BGR_CYAN


def export_json_report(
    result: AnalysisResult,
    config: AppConfig,
    output_path: str | Path,
    include_frame_telemetry: bool = False,
) -> Path:
    """Write structured JSON forensic review report to ``output_path``."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    valid_dists = [f.distance_px for f in result.frames if f.distance_px is not None]
    speeds = [f.speed_px_s for f in result.frames if f.distance_px is not None]

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "clip": {
            "video_path": result.video_path,
            "width": result.width,
            "height": result.height,
            "fps": round(result.fps, 3),
            "duration_sec": round(result.duration_sec, 3),
            "total_frames": len(result.frames),
        },
        "configuration": {
            "model_path": result.model_path,
            "preset": config.preset,
            "yolo_conf": config.yolo_conf,
            "crosshair_offset": [config.crosshair_offset_x, config.crosshair_offset_y],
            "thresholds": {
                "min_snap_vel": config.min_snap_vel,
                "min_snap_dist_px": config.min_snap_dist_px,
                "snap_hit_radius_px": config.snap_hit_radius_px,
                "lock_radius_px": config.lock_radius_px,
                "min_lock_frames": config.min_lock_frames,
                "linearity_thresh": config.linearity_thresh,
                "graze_band_px": config.graze_band_px,
                "relock_max_frames": config.relock_max_frames,
                "soft_lock_lag_ms": config.soft_lock_lag_ms,
                "target_switch_max_ms": config.target_switch_max_ms,
            },
            "pose_enabled": config.pose_enabled,
            "compute_device": result.compute_device,
            "class_mapping": config.class_mapping.to_dict(),
        },
        "summary": {
            "risk_score": result.recompute_risk_score(),
            "active_flag_counts": result.counts_by_severity(include_false_positives=False),
            "total_flag_counts": result.counts_by_severity(include_false_positives=True),
            "confirmed_count": sum(1 for e in result.events if e.status == "confirmed"),
            "false_positive_count": sum(1 for e in result.events if e.status == "false_positive"),
            "peak_speed_px_s": round(float(max(speeds, default=0.0)), 2),
            "mean_target_distance_px": round(float(np.mean(valid_dists)) if valid_dists else 0.0, 2),
            "behavior_profile": result.behavior_profile.to_dict(),
        },
        "flagged_events": [ev.to_dict() for ev in result.events],
    }

    if include_frame_telemetry:
        report["frame_telemetry"] = [
            {
                "frame_idx": f.frame_idx,
                "timestamp": round(f.timestamp, 4),
                "distance_px": round(f.distance_px, 2) if f.distance_px is not None else None,
                "approach_vel_px_s": round(f.approach_vel_px_s, 2),
                "speed_px_s": round(f.speed_px_s, 2),
                "accel_px_s2": round(f.accel_px_s2, 2),
                "linearity_ratio": round(f.linearity_ratio, 4) if f.linearity_ratio is not None else None,
                "lock_frames": f.lock_frames,
            }
            for f in result.frames
        ]

    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return out


def render_annotated_frame_bgr(
    frame_bgr: np.ndarray,
    ft: FrameTelemetry,
    trail_frames: list[FrameTelemetry],
    risk_score: int,
    show_boxes: bool = True,
    show_skeleton: bool = True,
    show_trail: bool = True,
    show_vector: bool = True,
    show_hud: bool = True,
) -> np.ndarray:
    """Draw forensic anti-cheat overlays onto a BGR video frame."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]
    ch_x, ch_y = int(round(ft.crosshair[0])), int(round(ft.crosshair[1]))

    # 1. Aim Trail (crosshair trajectory projected relative to active target)
    if show_trail and ft.active_target is not None and len(trail_frames) >= 2:
        cur_tcx, cur_tcy = ft.active_target.center
        pts: list[tuple[int, int, float]] = []
        for tf in trail_frames:
            if tf.active_target is None or tf.active_target.track_id != ft.active_target.track_id:
                continue
            # Position where crosshair was relative to current target center
            rel_cx = cur_tcx + (tf.crosshair[0] - tf.active_target.center[0])
            rel_cy = cur_tcy + (tf.crosshair[1] - tf.active_target.center[1])
            pts.append((int(round(rel_cx)), int(round(rel_cy)), tf.speed_px_s))

        for k in range(1, len(pts)):
            spd = pts[k][2]
            col = BGR_RED if spd >= 2200.0 else (BGR_ORANGE if spd >= 1100.0 else BGR_CYAN)
            thickness = 2 if k >= len(pts) - 5 else 1
            cv2.line(canvas, (pts[k - 1][0], pts[k - 1][1]), (pts[k][0], pts[k][1]), col, thickness, cv2.LINE_AA)

    # 2. Detected Bounding Boxes
    if show_boxes:
        for box in ft.boxes:
            x1, y1, x2, y2 = (int(round(box.bbox[0])), int(round(box.bbox[1])), int(round(box.bbox[2])), int(round(box.bbox[3])))
            is_active = ft.active_target is not None and box.track_id in (
                ft.active_target.track_id,
                ft.active_target.track_id - 100_000,
            )
            color = _severity_bgr(ft.active_severity) if is_active else BGR_GREEN
            thick = 2 if is_active else 1
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thick, cv2.LINE_AA)
            tag = f"#{box.track_id} {box.class_name} {box.conf:.2f}"
            cv2.putText(
                canvas,
                tag,
                (x1, max(16, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    # 2b. 9-Bone Skeleton Wireframe & Active Locked Bone Highlight
    if show_skeleton:
        for box in ft.boxes:
            if not box.keypoints:
                continue
            is_active = ft.active_target is not None and box.track_id in (
                ft.active_target.track_id,
                ft.active_target.track_id - 100_000,
            )
            bone_col = (255, 195, 70) if is_active else (180, 210, 95)
            for b_a, b_b in SKELETON_EDGES:
                pa = box.keypoints.get(b_a)
                pb = box.keypoints.get(b_b)
                if pa is not None and pb is not None:
                    cv2.line(
                        canvas,
                        (int(round(pa[0])), int(round(pa[1]))),
                        (int(round(pb[0])), int(round(pb[1]))),
                        bone_col,
                        1,
                        cv2.LINE_AA,
                    )
            for b_name, pt in box.keypoints.items():
                px_i, py_i = int(round(pt[0])), int(round(pt[1]))
                if is_active and ft.nearest_bone == b_name:
                    cv2.circle(canvas, (px_i, py_i), 4, (140, 65, 255), -1, cv2.LINE_AA)
                else:
                    cv2.circle(canvas, (px_i, py_i), 2, bone_col, -1, cv2.LINE_AA)

    # 3. Target Vector + Calibrated Crosshair Reticle
    if show_vector and ft.active_target is not None:
        tx, ty = int(round(ft.active_target.center[0])), int(round(ft.active_target.center[1]))
        if ft.nearest_bone:
            for box in ft.boxes:
                if box.track_id in (ft.active_target.track_id, ft.active_target.track_id - 100_000):
                    if ft.nearest_bone in box.keypoints:
                        tx = int(round(box.keypoints[ft.nearest_bone][0]))
                        ty = int(round(box.keypoints[ft.nearest_bone][1]))
                    break
        vec_col = _severity_bgr(ft.active_severity)
        cv2.line(canvas, (ch_x, ch_y), (tx, ty), vec_col, 2, cv2.LINE_AA)
        cv2.circle(canvas, (tx, ty), 4, vec_col, -1, cv2.LINE_AA)

    cv2.circle(canvas, (ch_x, ch_y), 9, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.line(canvas, (ch_x - 13, ch_y), (ch_x - 4, ch_y), BGR_CYAN, 1, cv2.LINE_AA)
    cv2.line(canvas, (ch_x + 4, ch_y), (ch_x + 13, ch_y), BGR_CYAN, 1, cv2.LINE_AA)
    cv2.line(canvas, (ch_x, ch_y - 13), (ch_x, ch_y - 4), BGR_CYAN, 1, cv2.LINE_AA)
    cv2.line(canvas, (ch_x, ch_y + 4), (ch_x, ch_y + 13), BGR_CYAN, 1, cv2.LINE_AA)

    # 4. Live Telemetry HUD + Active Anomaly Alert Banner
    if show_hud:
        overlay = canvas.copy()
        hud_w = min(w - 24, 680)
        cv2.rectangle(overlay, (14, 14), (14 + hud_w, 64), BGR_PANEL, -1)
        cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)
        cv2.rectangle(canvas, (14, 14), (14 + hud_w, 64), (65, 75, 95), 1)

        eff_d = (
            ft.nearest_bone_dist_px
            if (ft.nearest_bone_dist_px is not None and ft.distance_px is not None and ft.nearest_bone_dist_px < ft.distance_px)
            else ft.distance_px
        )
        dist_str = f"{eff_d:5.1f} px" if eff_d is not None else "  --  px"
        bone_tag = (ft.nearest_bone or "--").upper()[:8]
        hud_line = (
            f"DIST: {dist_str} [{bone_tag}] | VEL: {ft.speed_px_s:5.0f} px/s | "
            f"LOCK: {ft.lock_frames:2d}f | RISK: {risk_score}/100"
        )
        cv2.putText(canvas, hud_line, (24, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.49, BGR_TEXT, 1, cv2.LINE_AA)

        if ft.active_severity and ft.active_label:
            sev_col = _severity_bgr(ft.active_severity)
            badge = f"[{ft.active_severity}] {ft.active_label}  @ {ft.timestamp:05.2f}s"
            cv2.rectangle(canvas, (14, 72), (350, 106), sev_col, -1)
            cv2.putText(canvas, badge, (24, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (15, 15, 18), 2, cv2.LINE_AA)

    return canvas


def _merge_highlight_frame_ranges(
    result: AnalysisResult,
    pad_before_sec: float = 1.5,
    pad_after_sec: float = 1.0,
) -> list[tuple[int, int]]:
    """Merge overlapping ``[start_frame, end_frame]`` intervals around active flagged events."""
    if not result.frames:
        return []

    min_f = result.frames[0].frame_idx
    max_f = result.frames[-1].frame_idx

    active_events = [e for e in result.events if e.status != "false_positive"]
    if not active_events:
        return [(min_f, max_f)]

    pad_pre = int(round(pad_before_sec * result.fps))
    pad_post = int(round(pad_after_sec * result.fps))

    intervals: list[tuple[int, int]] = []
    for ev in active_events:
        s = max(min_f, ev.start_frame - pad_pre)
        e = min(max_f, ev.end_frame + pad_post)
        intervals.append((s, e))

    intervals.sort(key=lambda x: x[0])
    merged: list[tuple[int, int]] = [intervals[0]]
    for s, e in intervals[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + int(round(0.4 * result.fps)):
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


class ExportVideoWorker(QThread):
    """Background QThread rendering annotated highlight MP4 clips via OpenCV (+ FFmpeg H.264 remux)."""

    progressChanged = Signal(int, int, str)
    exportFinished = Signal(str)
    exportFailed = Signal(str)
    exportCancelled = Signal()

    def __init__(
        self,
        result: AnalysisResult,
        config: AppConfig,
        output_path: str | Path,
        highlights_only: bool = True,
    ) -> None:
        super().__init__()
        self.result = result
        self.config = config
        self.output_path = Path(output_path)
        self.highlights_only = highlights_only
        self._cancelled = False

    def request_cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            res = self.result
            if not res.video_path or not Path(res.video_path).exists():
                raise FileNotFoundError(f"Source video file is unavailable: {res.video_path}")

            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            from app.core.downloader import resolve_ffmpeg_path

            ffmpeg_bin = resolve_ffmpeg_path()
            raw_mp4 = (
                self.output_path.with_suffix(".opencv_tmp.mp4")
                if ffmpeg_bin is not None
                else self.output_path
            )

            ranges = (
                _merge_highlight_frame_ranges(res)
                if self.highlights_only
                else ([(res.frames[0].frame_idx, res.frames[-1].frame_idx)] if res.frames else [])
            )
            total_to_write = sum((e - s + 1) for s, e in ranges)
            if total_to_write <= 0:
                raise RuntimeError("No frames available to render.")

            cap = cv2.VideoCapture(res.video_path)
            if not cap.isOpened():
                raise RuntimeError(f"Could not open source video: {res.video_path}")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(raw_mp4), fourcc, res.fps, (res.width, res.height))
            if not writer.isOpened():
                cap.release()
                raise RuntimeError(f"Could not initialize MP4 writer at: {raw_mp4}")

            written = 0
            risk_score = res.recompute_risk_score()

            try:
                for seg_idx, (start_f, end_f) in enumerate(ranges):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_f))
                    for f_idx in range(start_f, end_f + 1):
                        if self._cancelled:
                            raise InterruptedError("Export cancelled by user.")
                        ok, frame_bgr = cap.read()
                        if not ok or frame_bgr is None:
                            break
                        ft = res.frame_at(f_idx)
                        if ft is not None:
                            trail_slice = res.trail_ending_at(f_idx, window=16)
                            annotated = render_annotated_frame_bgr(
                                frame_bgr=frame_bgr,
                                ft=ft,
                                trail_frames=trail_slice,
                                risk_score=risk_score,
                                show_boxes=self.config.show_boxes,
                                show_skeleton=self.config.show_skeleton,
                                show_trail=self.config.show_trail,
                                show_vector=self.config.show_vector,
                                show_hud=self.config.show_hud,
                            )
                        else:
                            annotated = frame_bgr
                        writer.write(annotated)
                        written += 1
                        if written % 15 == 0 or written == total_to_write:
                            self.progressChanged.emit(
                                written,
                                total_to_write,
                                f"Rendering annotated MP4 ({written}/{total_to_write} frames, segment {seg_idx + 1}/{len(ranges)})...",
                            )
            finally:
                writer.release()
                cap.release()

            # Optional H.264 transcode if FFmpeg is installed
            if ffmpeg_bin is not None and raw_mp4 != self.output_path:
                self.progressChanged.emit(total_to_write, total_to_write, "Encoding H.264 MP4 with FFmpeg...")
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    str(raw_mp4),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.output_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if proc.returncode == 0 and self.output_path.exists():
                    raw_mp4.unlink(missing_ok=True)
                else:
                    logger.warning("FFmpeg H.264 encode failed (%s); keeping mp4v output.", proc.stderr)
                    raw_mp4.replace(self.output_path)

            self.exportFinished.emit(str(self.output_path))
        except InterruptedError:
            try:
                if "raw_mp4" in locals() and isinstance(raw_mp4, Path):
                    raw_mp4.unlink(missing_ok=True)
                self.output_path.unlink(missing_ok=True)
            except OSError:
                pass
            self.exportCancelled.emit()
        except Exception as exc:
            logger.exception("Annotated MP4 export failed")
            self.exportFailed.emit(str(exc))
