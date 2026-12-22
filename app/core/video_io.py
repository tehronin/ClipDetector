"""Video metadata extraction, random-access frame grabbing, and background analysis QThread.

Ensures OpenCV decoding and YOLO inference execute strictly off the GUI thread so
video playback and scrubbing remain responsive at 60 FPS.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from app.config import AppConfig, ClassMapping
from app.core.analyzer import (
    AnalysisResult,
    FlaggedEvent,
    KinematicAnalyzer,
    generate_synthetic_telemetry,
    load_inference_cache,
    save_inference_cache,
)
from app.core.detector import RawFrameInference, YoloDetector, auto_map_classes

logger = logging.getLogger(__name__)

SUPPORTED_VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".m4v"}


@dataclass
class VideoMetadata:
    """Basic container and stream properties of a loaded gameplay clip."""

    path: str
    filename: str
    width: int
    height: int
    fps: float
    frame_count: int
    duration_sec: float
    codec: str

    @property
    def resolution_label(self) -> str:
        return f"{self.width}x{self.height}"


def _probe_empirical_fps(cap: cv2.VideoCapture, fallback_fps: float = 60.0) -> float:
    """Estimate real playback FPS from initial frame timestamps (handles broken WebM 1000fps / Twitch 90k tbr headers)."""
    timestamps_ms: list[float] = []
    for _ in range(28):
        ok = cap.grab()
        if not ok:
            break
        ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        if math.isfinite(ms) and ms >= 0.0:
            timestamps_ms.append(ms)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)

    deltas = [
        timestamps_ms[i] - timestamps_ms[i - 1]
        for i in range(1, len(timestamps_ms))
        if 0.5 < (timestamps_ms[i] - timestamps_ms[i - 1]) < 250.0
    ]
    if len(deltas) >= 4:
        med_ms = float(np.median(deltas))
        if med_ms > 0.5:
            est = 1000.0 / med_ms
            # Snap common NTSC/web framerates cleanly
            for std_fps in (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0, 120.0, 144.0, 240.0):
                if abs(est - std_fps) / std_fps < 0.025:
                    return std_fps
            return round(est, 3)
    return fallback_fps


def extract_video_metadata(video_path: str | Path) -> VideoMetadata:
    """Extract resolution, framerate, frame count, codec, and duration via OpenCV."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {path}")

    try:
        width = max(1, int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = max(1, int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = max(0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ") or "unknown"

        # YouTube WebM & Twitch HLS remuxes often report 1000.0 or 90000.0 timebase instead of real FPS
        if not math.isfinite(raw_fps) or raw_fps <= 1.0 or raw_fps > 245.0:
            fps = _probe_empirical_fps(cap, fallback_fps=60.0)
        else:
            fps = raw_fps

        if frame_count <= 0 or raw_fps > 245.0:
            cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0)
            msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            duration_sec = max(0.0, msec / 1000.0)
            if duration_sec > 0.0:
                frame_count = max(1, int(round(duration_sec * fps)))
            elif frame_count > 0:
                duration_sec = frame_count / fps
        else:
            duration_sec = frame_count / fps

        return VideoMetadata(
            path=str(path.resolve()),
            filename=path.name,
            width=width,
            height=height,
            fps=fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
            codec=codec,
        )
    finally:
        cap.release()


class RandomAccessFrameReader:
    """Thread-safe OpenCV RGB frame reader with LRU cache for instant frame-stepping."""

    def __init__(self, cache_size: int = 36) -> None:
        self._lock = threading.Lock()
        self._cap: cv2.VideoCapture | None = None
        self._path: str = ""
        self._last_decoded_idx: int = -2
        self._cache_size = cache_size
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

    def open(self, video_path: str | Path) -> None:
        with self._lock:
            self._release_unlocked()
            self._path = str(video_path)
            self._cap = cv2.VideoCapture(self._path)
            self._last_decoded_idx = -2
            self._cache.clear()

    def close(self) -> None:
        with self._lock:
            self._release_unlocked()

    def _release_unlocked(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._cache.clear()
        self._last_decoded_idx = -2

    def read_rgb(self, frame_idx: int) -> np.ndarray | None:
        """Return contiguous ``(H, W, 3)`` uint8 RGB array for ``frame_idx``."""
        frame_idx = max(0, int(frame_idx))
        with self._lock:
            if frame_idx in self._cache:
                self._cache.move_to_end(frame_idx)
                return self._cache[frame_idx]

            if self._cap is None or not self._cap.isOpened():
                if not self._path:
                    return None
                self._cap = cv2.VideoCapture(self._path)
                if not self._cap.isOpened():
                    return None
                self._last_decoded_idx = -2

            # Avoid expensive keyframe seek when advancing 1..4 frames forward
            gap = frame_idx - self._last_decoded_idx
            if 1 <= gap <= 4:
                for _ in range(gap - 1):
                    self._cap.grab()
            else:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, float(frame_idx))

            ok, bgr = self._cap.read()
            if not ok or bgr is None:
                return None

            self._last_decoded_idx = frame_idx
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            self._cache[frame_idx] = rgb
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return rgb


class AnalysisWorker(QThread):
    """Background worker QThread running OpenCV frame reading + YOLO + ByteTrack + KinematicAnalyzer."""

    progressChanged = Signal(int, int, str)  # (current_frame, total_frames, status_msg)
    analysisFinished = Signal(object)  # AnalysisResult
    analysisFailed = Signal(str)
    analysisCancelled = Signal()

    def __init__(
        self,
        video_meta: VideoMetadata,
        config: AppConfig,
        previous_events: list[FlaggedEvent] | None = None,
        force_reanalyze: bool = False,
        clip_range_sec: tuple[float, float] | None = None,
    ) -> None:
        super().__init__()
        self.video_meta = video_meta
        # Work on an isolated copy of AppConfig so the background thread never mutates GUI-owned state
        self.config = replace(
            config,
            class_mapping=ClassMapping.from_dict(config.class_mapping.to_dict()),
        )
        self.previous_events = previous_events
        self.force_reanalyze = force_reanalyze
        self.clip_range_sec = clip_range_sec
        self._cancel_requested = False

    def request_cancel(self) -> None:
        """Signal the background inference loop to abort cleanly."""
        self._cancel_requested = True

    def run(self) -> None:
        try:
            meta = self.video_meta
            model_path = self.config.model_path.strip()

            max_video_frame = max(0, meta.frame_count - 1)
            start_frame = 0
            end_frame = max_video_frame
            req_frame_range: tuple[int, int] | None = None
            if self.clip_range_sec is not None and meta.duration_sec > 0:
                s_sec, e_sec = self.clip_range_sec
                start_frame = max(0, min(max_video_frame, int(round(s_sec * meta.fps))))
                end_frame = max(start_frame + 1, min(max_video_frame, int(round(e_sec * meta.fps))))
                if start_frame > 0 or end_frame < max_video_frame - 1:
                    req_frame_range = (start_frame, end_frame)

            # 1. Check sidecar cache first if allowed
            if not self.force_reanalyze and self.config.save_sidecar_cache and model_path:
                cached = load_inference_cache(
                    meta.path, model_path, self.config.yolo_conf, frame_range=req_frame_range
                )
                if cached is not None:
                    self.progressChanged.emit(1, 1, "Loaded cached detections; scoring kinematics...")
                    avail = cached["available_classes"]
                    if not self.config.class_mapping.active_class_ids(avail):
                        self.config.class_mapping = auto_map_classes(avail)
                    res = KinematicAnalyzer.analyze(
                        raw_frames=cached["raw_frames"],
                        width=meta.width,
                        height=meta.height,
                        fps=meta.fps,
                        config=self.config,
                        video_path=meta.path,
                        model_path=model_path,
                        available_classes=avail,
                        previous_events=self.previous_events or cached["events"],
                    )
                    res.compute_device = "Sidecar Cache"
                    self.analysisFinished.emit(res)
                    return

            if not model_path or not Path(model_path).exists():
                raise FileNotFoundError(
                    "Please select a valid YOLO .pt or .onnx model file before running Analyze "
                    "(or click 'Demo' in the top bar to test with synthetic gameplay)."
                )

            target_span = max(1, end_frame - start_frame + 1)
            self.progressChanged.emit(0, target_span, "Loading YOLO + Pose models & ByteTrack...")
            detector = YoloDetector(
                model_path=model_path,
                conf_thresh=self.config.yolo_conf,
                iou_thresh=self.config.yolo_iou,
                use_gpu=self.config.use_gpu,
                pose_enabled=self.config.pose_enabled,
                pose_model_path=self.config.pose_model_path,
            )

            # Auto-populate class mapping if none mapped yet
            if not (
                self.config.class_mapping.head
                or self.config.class_mapping.body
                or self.config.class_mapping.enemy
            ):
                self.config.class_mapping = auto_map_classes(detector.names)

            cap = cv2.VideoCapture(meta.path)
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video stream: {meta.path}")

            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))

            raw_frames: list[RawFrameInference] = []
            frame_idx = start_frame
            processed = 0
            prev_pts_sec = (start_frame / max(meta.fps, 1.0)) - (1.0 / max(meta.fps, 1.0))
            last_ui_tick = 0.0
            t0 = time.perf_counter()

            try:
                while frame_idx <= end_frame:
                    if self._cancel_requested:
                        self.analysisCancelled.emit()
                        return

                    ok, frame_bgr = cap.read()
                    if not ok or frame_bgr is None:
                        break

                    pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    pts_sec = pos_msec / 1000.0 if (math.isfinite(pos_msec) and pos_msec >= 0.0) else None
                    nominal_ts = frame_idx / max(meta.fps, 1.0)
                    if processed == 0:
                        eff_ts = pts_sec if (pts_sec is not None and abs(pts_sec - nominal_ts) < 2.0) else nominal_ts
                    elif pts_sec is not None and pts_sec > prev_pts_sec + 1e-4:
                        eff_ts = pts_sec
                    else:
                        eff_ts = max(prev_pts_sec + (1.0 / max(meta.fps, 1.0)), nominal_ts)
                    prev_pts_sec = eff_ts

                    rf = detector.process_frame(frame_bgr, frame_idx=frame_idx, fps=meta.fps, timestamp=eff_ts)
                    raw_frames.append(rf)
                    frame_idx += 1
                    processed += 1

                    now = time.perf_counter()
                    if (now - last_ui_tick) >= 0.06 or processed == target_span:
                        elapsed = max(now - t0, 1e-3)
                        proc_fps = processed / elapsed
                        short_dev = "CUDA" if "CUDA" in detector.device_label else detector.device_label
                        self.progressChanged.emit(
                            processed,
                            max(target_span, processed),
                            f"[{short_dev}] Frame {processed}/{max(target_span, processed)} ({proc_fps:.1f} fps)",
                        )
                        last_ui_tick = now
            finally:
                cap.release()

            if self._cancel_requested:
                self.analysisCancelled.emit()
                return

            self.progressChanged.emit(frame_idx, max(1, frame_idx), "Computing kinematics & legitbot profile...")
            result = KinematicAnalyzer.analyze(
                raw_frames=raw_frames,
                width=meta.width,
                height=meta.height,
                fps=meta.fps,
                config=self.config,
                video_path=meta.path,
                model_path=model_path,
                available_classes=detector.names,
                previous_events=self.previous_events,
            )
            result.compute_device = detector.device_label

            if self.config.save_sidecar_cache:
                save_inference_cache(result)

            self.analysisFinished.emit(result)
        except Exception as exc:
            logger.exception("Background analysis failed")
            self.analysisFailed.emit(str(exc))


def build_synthetic_demo_session(
    output_video_path: str | Path,
    config: AppConfig,
    width: int = 1280,
    height: int = 720,
    fps: float = 60.0,
    duration_sec: float = 15.0,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[VideoMetadata, AnalysisResult]:
    """Render a playable synthetic FPS target-range MP4 and return its pre-analyzed session.

    Useful for verifying the entire ClipGuard review desk (libmpv OSD, QPainter step,
    zoom, timeline ticks, PyQtGraph playhead, and MP4 export) without external files.
    """
    out_path = Path(output_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_frames = generate_synthetic_telemetry(
        width=width,
        height=height,
        fps=fps,
        duration_sec=duration_sec,
        mode="anomalous",
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open OpenCV VideoWriter at {out_path}")

    grid_offset_x = 0.0
    grid_offset_y = 0.0
    ch_x, ch_y = int(width // 2), int(height // 2)

    try:
        total = len(raw_frames)
        for idx, rf in enumerate(raw_frames):
            frame = np.full((height, width, 3), (22, 24, 30), dtype=np.uint8)
            # Scroll background grid opposite camera pan to simulate real camera rotation
            grid_offset_x = (grid_offset_x - rf.camera_delta[0]) % 80.0
            grid_offset_y = (grid_offset_y - rf.camera_delta[1]) % 80.0

            for gx in range(int(grid_offset_x), width, 80):
                cv2.line(frame, (gx, 0), (gx, height), (34, 38, 48), 1)
            for gy in range(int(grid_offset_y), height, 80):
                cv2.line(frame, (0, gy), (width, gy), (34, 38, 48), 1)

            # Horizon line
            cv2.line(frame, (0, ch_y + 40), (width, ch_y + 40), (48, 54, 68), 1)

            # Draw synthetic enemy silhouette
            for box in rf.boxes:
                x1, y1, x2, y2 = (int(box.bbox[0]), int(box.bbox[1]), int(box.bbox[2]), int(box.bbox[3]))
                if box.class_id == 0:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (55, 75, 145), -1)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 110, 200), 2)
                elif box.class_id == 7:
                    cx, cy = int(box.center[0]), int(box.center[1])
                    rad = max(6, int(0.5 * (x2 - x1)))
                    cv2.circle(frame, (cx, cy), rad, (75, 115, 225), -1, cv2.LINE_AA)

            # Subtle in-game static center crosshair (+ hitmarker flare on synthetic shots)
            cv2.line(frame, (ch_x - 8, ch_y), (ch_x - 3, ch_y), (180, 240, 180), 1)
            cv2.line(frame, (ch_x + 3, ch_y), (ch_x + 8, ch_y), (180, 240, 180), 1)
            cv2.line(frame, (ch_x, ch_y - 8), (ch_x, ch_y - 3), (180, 240, 180), 1)
            cv2.line(frame, (ch_x, ch_y + 3), (ch_x, ch_y + 8), (180, 240, 180), 1)
            if getattr(rf, "shot_fired", False):
                cv2.line(frame, (ch_x - 12, ch_y - 12), (ch_x - 5, ch_y - 5), (90, 225, 255), 2, cv2.LINE_AA)
                cv2.line(frame, (ch_x + 5, ch_y + 5), (ch_x + 12, ch_y + 12), (90, 225, 255), 2, cv2.LINE_AA)
                cv2.line(frame, (ch_x + 12, ch_y - 12), (ch_x + 5, ch_y - 5), (90, 225, 255), 2, cv2.LINE_AA)
                cv2.line(frame, (ch_x - 5, ch_y + 5), (ch_x - 12, ch_y + 12), (90, 225, 255), 2, cv2.LINE_AA)

            cv2.putText(
                frame,
                f"CLIPGUARD SYNTHETIC RANGE  |  {width}x{height} @ {fps:.0f} FPS  |  t={rf.timestamp:05.2f}s",
                (18, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (125, 135, 155),
                1,
                cv2.LINE_AA,
            )
            writer.write(frame)
            if progress_cb and idx % 20 == 0:
                progress_cb(idx + 1, total)
    finally:
        writer.release()

    demo_cfg = replace(config, class_mapping=ClassMapping(head=[7], body=[], enemy=[0, 1]))

    meta = extract_video_metadata(out_path)
    result = KinematicAnalyzer.analyze(
        raw_frames=raw_frames,
        width=width,
        height=height,
        fps=fps,
        config=demo_cfg,
        video_path=meta.path,
        model_path="synthetic_sunxds_demo",
        available_classes={0: "player", 7: "head"},
    )
    return meta, result


class SubclipSaveWorker(QThread):
    """Background worker trimming ``[start_sec, end_sec]`` into ``clipguard/clips/``."""

    saveFinished = Signal(str)
    saveFailed = Signal(str)

    def __init__(
        self,
        source_path: str | Path,
        start_sec: float,
        end_sec: float,
        output_path: str | Path,
    ) -> None:
        super().__init__()
        self.source_path = Path(source_path)
        self.start_sec = max(0.0, float(start_sec))
        self.end_sec = max(self.start_sec + 0.5, float(end_sec))
        self.output_path = Path(output_path)

    def run(self) -> None:
        try:
            import subprocess

            from app.core.downloader import resolve_ffmpeg_path

            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            ffmpeg_bin = resolve_ffmpeg_path()
            if ffmpeg_bin is not None:
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-ss",
                    f"{self.start_sec:.3f}",
                    "-to",
                    f"{self.end_sec:.3f}",
                    "-i",
                    str(self.source_path),
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "96k",
                    "-movflags",
                    "+faststart",
                    str(self.output_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                if proc.returncode == 0 and self.output_path.exists() and self.output_path.stat().st_size > 1024:
                    self.saveFinished.emit(str(self.output_path.resolve()))
                    return

            # Fallback to OpenCV frame-accurate trim if FFmpeg was unavailable or failed
            meta = extract_video_metadata(self.source_path)
            s_f = max(0, int(round(self.start_sec * meta.fps)))
            e_f = min(max(0, meta.frame_count - 1), int(round(self.end_sec * meta.fps)))
            cap = cv2.VideoCapture(str(self.source_path))
            if not cap.isOpened():
                raise RuntimeError(f"Could not open source video: {self.source_path}")
            writer = cv2.VideoWriter(
                str(self.output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                meta.fps,
                (meta.width, meta.height),
            )
            try:
                cap.set(cv2.CAP_PROP_POS_FRAMES, float(s_f))
                for _ in range(s_f, e_f + 1):
                    ok, bgr = cap.read()
                    if not ok or bgr is None:
                        break
                    writer.write(bgr)
            finally:
                writer.release()
                cap.release()

            self.saveFinished.emit(str(self.output_path.resolve()))
        except Exception as exc:
            logger.exception("Failed to trim subclip")
            self.saveFailed.emit(str(exc))
