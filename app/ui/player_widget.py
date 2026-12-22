"""Embedded video player widget using libmpv (ASS OSD overlays) + QPainter frame view.

Windows Architecture Note:
``libmpv`` renders directly into a native Win32 ``HWND`` which occludes transparent
Qt widgets stacked over it. To avoid HWND airspace conflicts completely:
  1. During live ``libmpv`` playback, overlays (Boxes, Aim Trail, Target Vector,
     Live HUD) are rendered inside mpv's swapchain using ``mpv``'s native
     ``ASS/OSD`` vector overlay API, and 2x–4x Center Zoom uses ``video-zoom`` /
     ``video-pan-x`` / ``video-pan-y``.
  2. When paused or frame-stepping (or if ``libmpv-2.dll`` is missing on Windows),
     a ``QStackedWidget`` switches cleanly to ``FrameInspectCanvas``, a pure
     ``QPainter`` surface that renders anti-aliased vector overlays and crosshair
     magnification without ever layering transparent widgets atop ``libmpv``'s HWND.
"""

from __future__ import annotations

import locale
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.core.analyzer import (
    SEVERITY_ORANGE,
    SEVERITY_RED,
    SEVERITY_YELLOW,
    AnalysisResult,
    FrameTelemetry,
)
from app.core.detector import SKELETON_EDGES
from app.core.video_io import RandomAccessFrameReader, VideoMetadata

logger = logging.getLogger(__name__)


def _configure_windows_libmpv_search_paths() -> None:
    """Register local ``clipguard/`` and ``clipguard/bin/`` directories for ``libmpv-2.dll``."""
    if sys.platform != "win32":
        return
    project_root = Path(__file__).resolve().parents[2]
    candidate_dirs = [
        project_root,
        project_root / "bin",
        Path.cwd(),
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "mpv",
        Path("C:/mpv"),
    ]
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for d in candidate_dirs:
        if d and d.is_dir():
            d_str = str(d)
            if d_str not in path_parts:
                os.environ["PATH"] = d_str + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(d_str)
            except OSError:
                pass


_configure_windows_libmpv_search_paths()

MPV_AVAILABLE = False
MPV_IMPORT_ERROR = ""
try:
    import mpv as _mpv_module  # type: ignore[import-untyped]

    MPV_AVAILABLE = True
except (ImportError, OSError) as _exc:
    _mpv_module = None
    MPV_IMPORT_ERROR = str(_exc)


# ---------------------------------------------------------------------------
# Color & ASS Formatting Helpers
# ---------------------------------------------------------------------------


def _qcolor_for_severity(severity: str | None) -> QColor:
    if severity == SEVERITY_RED:
        return QColor("#ff3b5c")
    if severity == SEVERITY_ORANGE:
        return QColor("#ff9f1c")
    if severity == SEVERITY_YELLOW:
        return QColor("#ffd166")
    return QColor("#38bdf8")


def _ass_bgr_hex(r: int, g: int, b: int) -> str:
    """Convert RGB ints into ASS ``&HBBGGRR&`` color string."""
    return f"&H{b:02X}{g:02X}{r:02X}&"


def _ass_color_for_severity(severity: str | None) -> str:
    if severity == SEVERITY_RED:
        return _ass_bgr_hex(255, 59, 92)
    if severity == SEVERITY_ORANGE:
        return _ass_bgr_hex(255, 159, 28)
    if severity == SEVERITY_YELLOW:
        return _ass_bgr_hex(255, 209, 102)
    return _ass_bgr_hex(56, 189, 248)


def _escape_ass_text(text: str) -> str:
    """Sanitize dynamic text so braces/backslashes cannot break ASS tag parsing."""
    return (
        str(text)
        .replace("\\", "/")
        .replace("{", "(")
        .replace("}", ")")
        .replace("\n", " ")
        .replace("\r", "")
    )


def _ass_line_quad(x1: float, y1: float, x2: float, y2: float, half_w: float = 1.2) -> str:
    """Construct an ASS ``\\p1`` closed polygon command representing a line segment."""
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 0.5:
        return ""
    nx = -dy / length * half_w
    ny = dx / length * half_w
    p1x, p1y = int(round(x1 + nx)), int(round(y1 + ny))
    p2x, p2y = int(round(x2 + nx)), int(round(y2 + ny))
    p3x, p3y = int(round(x2 - nx)), int(round(y2 - ny))
    p4x, p4y = int(round(x1 - nx)), int(round(y1 - ny))
    return f"m {p1x} {p1y} l {p2x} {p2y} {p3x} {p3y} {p4x} {p4y}"


def build_ass_overlay_events(
    ft: FrameTelemetry,
    trail_frames: list[FrameTelemetry],
    risk_score: int,
    show_boxes: bool,
    show_trail: bool,
    show_vector: bool,
    show_hud: bool,
    show_skeleton: bool = True,
) -> str:
    """Build mpv ``ass-events`` payload aligned to native video pixel coordinates."""
    events: list[str] = []
    ch_x, ch_y = ft.crosshair

    # 1. Aim Trail
    if show_trail and ft.active_target is not None and len(trail_frames) >= 2:
        cur_tcx, cur_tcy = ft.active_target.center
        pts: list[tuple[float, float, float]] = []
        for tf in trail_frames:
            if tf.active_target is None or tf.active_target.track_id != ft.active_target.track_id:
                continue
            rx = cur_tcx + (tf.crosshair[0] - tf.active_target.center[0])
            ry = cur_tcy + (tf.crosshair[1] - tf.active_target.center[1])
            pts.append((rx, ry, tf.speed_px_s))

        for k in range(1, len(pts)):
            spd = pts[k][2]
            col = (
                _ass_bgr_hex(255, 59, 92)
                if spd >= 2200.0
                else (_ass_bgr_hex(255, 159, 28) if spd >= 1100.0 else _ass_bgr_hex(56, 189, 248))
            )
            quad = _ass_line_quad(pts[k - 1][0], pts[k - 1][1], pts[k][0], pts[k][1], half_w=1.5)
            if quad:
                events.append(f"{{\\an7\\pos(0,0)\\bord0\\shad0\\1c{col}\\1a&H20&\\p1}}{quad}{{\\p0}}")

    # 2. Detected Boxes
    if show_boxes:
        for box in ft.boxes:
            x1, y1, x2, y2 = (
                int(round(box.bbox[0])),
                int(round(box.bbox[1])),
                int(round(box.bbox[2])),
                int(round(box.bbox[3])),
            )
            is_active = ft.active_target is not None and box.track_id in (
                ft.active_target.track_id,
                ft.active_target.track_id - 100_000,
            )
            col = _ass_color_for_severity(ft.active_severity) if is_active else _ass_bgr_hex(80, 230, 120)
            bord = 2.5 if is_active else 1.5
            rect_cmd = f"m {x1} {y1} l {x2} {y1} {x2} {y2} {x1} {y2} {x1} {y1}"
            events.append(f"{{\\an7\\pos(0,0)\\1a&HFF&\\bord{bord}\\shad0\\3c{col}\\p1}}{rect_cmd}{{\\p0}}")
            lbl = _escape_ass_text(f"#{box.track_id} {box.class_name} {box.conf:.2f}")
            ty = max(4, y1 - 20)
            events.append(
                f"{{\\an7\\pos({x1},{ty})\\fnConsolas\\fs17\\b1\\bord1.5\\shad0\\1c{col}\\3c&H141010&}}{lbl}"
            )

    # 2b. 9-Bone Skeleton Wireframe
    if show_skeleton:
        bs = chr(92)
        sk_active_col = _ass_bgr_hex(56, 205, 255)
        sk_idle_col = _ass_bgr_hex(110, 220, 180)
        sk_hot_col = _ass_bgr_hex(251, 113, 133)
        for box in ft.boxes:
            if not box.keypoints:
                continue
            is_active = ft.active_target is not None and box.track_id in (
                ft.active_target.track_id,
                ft.active_target.track_id - 100_000,
            )
            col_sk = sk_active_col if is_active else sk_idle_col
            seg_cmds: list[str] = []
            for b_a, b_b in SKELETON_EDGES:
                pa = box.keypoints.get(b_a)
                pb = box.keypoints.get(b_b)
                if pa is not None and pb is not None:
                    q = _ass_line_quad(pa[0], pa[1], pb[0], pb[1], half_w=1.1 if is_active else 0.9)
                    if q:
                        seg_cmds.append(q)
            if seg_cmds:
                events.append(
                    f"{{{bs}an7{bs}pos(0,0){bs}bord0{bs}shad0{bs}1c{col_sk}{bs}1a&H28&{bs}p1}}"
                    f"{' '.join(seg_cmds)}{{{bs}p0}}"
                )
            if is_active and ft.nearest_bone and ft.nearest_bone in box.keypoints:
                bx_i = int(round(box.keypoints[ft.nearest_bone][0]))
                by_i = int(round(box.keypoints[ft.nearest_bone][1]))
                dot_cmd = f"m {bx_i - 4} {by_i - 4} l {bx_i + 4} {by_i - 4} {bx_i + 4} {by_i + 4} {bx_i - 4} {by_i + 4}"
                events.append(f"{{{bs}an7{bs}pos(0,0){bs}bord0{bs}shad0{bs}1c{sk_hot_col}{bs}p1}}{dot_cmd}{{{bs}p0}}")

    # 3. Target Vector + Crosshair Reticle
    if show_vector and ft.active_target is not None:
        tx, ty_f = ft.active_target.center
        if ft.nearest_bone:
            for box in ft.boxes:
                if box.track_id in (ft.active_target.track_id, ft.active_target.track_id - 100_000):
                    if ft.nearest_bone in box.keypoints:
                        tx, ty_f = box.keypoints[ft.nearest_bone][0], box.keypoints[ft.nearest_bone][1]
                    break
        vcol = _ass_color_for_severity(ft.active_severity)
        quad = _ass_line_quad(ch_x, ch_y, tx, ty_f, half_w=1.6)
        if quad:
            events.append(f"{{\\an7\\pos(0,0)\\bord0\\shad0\\1c{vcol}\\p1}}{quad}{{\\p0}}")

    cx_i, cy_i = int(round(ch_x)), int(round(ch_y))
    ch_col = _ass_bgr_hex(56, 225, 248)
    cross_cmd = (
        _ass_line_quad(cx_i - 12, cy_i, cx_i - 4, cy_i, 1.0)
        + " "
        + _ass_line_quad(cx_i + 4, cy_i, cx_i + 12, cy_i, 1.0)
        + " "
        + _ass_line_quad(cx_i, cy_i - 12, cx_i, cy_i - 4, 1.0)
        + " "
        + _ass_line_quad(cx_i, cy_i + 4, cx_i, cy_i + 12, 1.0)
    ).strip()
    if cross_cmd:
        events.append(f"{{\\an7\\pos(0,0)\\bord0\\shad0\\1c{ch_col}\\p1}}{cross_cmd}{{\\p0}}")

    # 4. Live Telemetry HUD
    if show_hud:
        eff_d = (
            ft.nearest_bone_dist_px
            if (ft.nearest_bone_dist_px is not None and ft.distance_px is not None and ft.nearest_bone_dist_px < ft.distance_px)
            else ft.distance_px
        )
        dist_str = f"{eff_d:5.1f} px" if eff_d is not None else "  --  px"
        bone_tag = (ft.nearest_bone or "--").upper()[:8]
        hud_txt = (
            f"DIST: {dist_str} ({bone_tag}) | VEL: {ft.speed_px_s:5.0f} px/s | "
            f"LOCK: {ft.lock_frames:2d}f | RISK: {risk_score}/100"
        )
        bg_cmd = "m 14 14 l 720 14 720 56 14 56"
        events.append(f"{{\\an7\\pos(0,0)\\bord1\\1c&H1C1614&\\1a&H38&\\3c&H5E4B3E&\\p1}}{bg_cmd}{{\\p0}}")
        events.append(
            f"{{\\an7\\pos(26,23)\\fnConsolas\\fs21\\b1\\bord1.5\\shad0\\1c&HF8F2EE&\\3c&H121010&}}{hud_txt}"
        )
        if ft.active_severity and ft.active_label:
            acol = _ass_color_for_severity(ft.active_severity)
            alert_bg = "m 14 62 l 350 62 350 96 14 96"
            events.append(f"{{\\an7\\pos(0,0)\\bord0\\1c{acol}\\1a&H18&\\p1}}{alert_bg}{{\\p0}}")
            events.append(
                f"{{\\an7\\pos(24,68)\\fnConsolas\\fs20\\b1\\bord0\\shad0\\1c&H121215&}}"
                f"[{ft.active_severity}] {ft.active_label}"
            )

    return "\n".join(events)


# ---------------------------------------------------------------------------
# QPainter Frame Inspection Surface (Paused / Frame-Step / Fallback Mode)
# ---------------------------------------------------------------------------


class FrameInspectCanvas(QWidget):
    """Pure QPainter video frame + telemetry overlay surface with 2x–4x crosshair zoom."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(480, 270)
        self._frame_rgb: np.ndarray | None = None
        self._qimage: QImage | None = None
        self._telemetry: FrameTelemetry | None = None
        self._trail_frames: list[FrameTelemetry] = []
        self._risk_score: int = 0
        self._crosshair_offset: tuple[int, int] = (0, 0)

        self.show_boxes: bool = True
        self.show_skeleton: bool = True
        self.show_trail: bool = True
        self.show_vector: bool = True
        self.show_hud: bool = True
        self.zoom_factor: float = 1.0

    def set_frame_and_telemetry(
        self,
        frame_rgb: np.ndarray | None,
        telemetry: FrameTelemetry | None,
        trail_frames: list[FrameTelemetry],
        risk_score: int,
        crosshair_offset: tuple[int, int],
    ) -> None:
        self._frame_rgb = frame_rgb
        if frame_rgb is not None:
            h, w, ch = frame_rgb.shape
            self._qimage = QImage(frame_rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        else:
            self._qimage = None
        self._telemetry = telemetry
        self._trail_frames = trail_frames
        self._risk_score = risk_score
        self._crosshair_offset = crosshair_offset
        self.update()

    def clear_surface(self) -> None:
        self._frame_rgb = None
        self._qimage = None
        self._telemetry = None
        self._trail_frames = []
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        rect = self.rect()
        painter.fillRect(rect, QColor("#0d1017"))

        if self._qimage is None or self._qimage.isNull():
            painter.setPen(QColor("#64748b"))
            painter.setFont(QFont("Segoe UI", 11))
            painter.drawText(
                rect,
                Qt.AlignmentFlag.AlignCenter,
                "Drop an FPS gameplay clip (.mp4, .mkv, .avi, .mov) or click 'Open Clip' / 'Demo'",
            )
            painter.end()
            return

        vid_w = float(self._qimage.width())
        vid_h = float(self._qimage.height())
        ch_x = vid_w * 0.5 + float(self._crosshair_offset[0])
        ch_y = vid_h * 0.5 + float(self._crosshair_offset[1])
        if self._telemetry is not None:
            ch_x, ch_y = self._telemetry.crosshair

        # Compute letterboxed destination rectangle inside widget
        scale_fit = min(rect.width() / max(1.0, vid_w), rect.height() / max(1.0, vid_h))
        dst_w = vid_w * scale_fit
        dst_h = vid_h * scale_fit
        dst_x = (rect.width() - dst_w) * 0.5
        dst_y = (rect.height() - dst_h) * 0.5
        dst_rect = QRectF(dst_x, dst_y, dst_w, dst_h)

        # Compute source crop rectangle in video space for 1x / 2x / 4x center zoom around crosshair
        zf = max(1.0, float(self.zoom_factor))
        src_w = vid_w / zf
        src_h = vid_h / zf
        src_x = max(0.0, min(vid_w - src_w, ch_x - src_w * 0.5))
        src_y = max(0.0, min(vid_h - src_h, ch_y - src_h * 0.5))
        src_rect = QRectF(src_x, src_y, src_w, src_h)

        painter.save()
        painter.setClipRect(dst_rect)
        painter.drawImage(dst_rect, self._qimage, src_rect)

        def to_screen(vx: float, vy: float) -> QPointF:
            sx = dst_x + ((vx - src_x) / src_w) * dst_w
            sy = dst_y + ((vy - src_y) / src_h) * dst_h
            return QPointF(sx, sy)

        ft = self._telemetry
        if ft is not None:
            # 1. Aim Trail
            if self.show_trail and ft.active_target is not None and len(self._trail_frames) >= 2:
                cur_tcx, cur_tcy = ft.active_target.center
                pts: list[tuple[QPointF, float]] = []
                for tf in self._trail_frames:
                    if tf.active_target is None or tf.active_target.track_id != ft.active_target.track_id:
                        continue
                    rx = cur_tcx + (tf.crosshair[0] - tf.active_target.center[0])
                    ry = cur_tcy + (tf.crosshair[1] - tf.active_target.center[1])
                    pts.append((to_screen(rx, ry), tf.speed_px_s))

                for k in range(1, len(pts)):
                    spd = pts[k][1]
                    col = (
                        QColor("#ff3b5c")
                        if spd >= 2200.0
                        else (QColor("#ff9f1c") if spd >= 1100.0 else QColor("#38bdf8"))
                    )
                    pen = QPen(col, 2.2 if k >= len(pts) - 4 else 1.4)
                    painter.setPen(pen)
                    painter.drawLine(pts[k - 1][0], pts[k][0])

            # 2. Detected Boxes
            if self.show_boxes:
                box_font = QFont("Consolas", 9, QFont.Weight.Bold)
                painter.setFont(box_font)
                placed_lbl_rects: list[QRectF] = []
                for box in ft.boxes:
                    tl = to_screen(box.bbox[0], box.bbox[1])
                    br = to_screen(box.bbox[2], box.bbox[3])
                    b_rect = QRectF(tl, br)
                    is_active = ft.active_target is not None and box.track_id in (
                        ft.active_target.track_id,
                        ft.active_target.track_id - 100_000,
                    )
                    col = _qcolor_for_severity(ft.active_severity) if is_active else QColor("#4ade80")
                    painter.setPen(QPen(col, 2.2 if is_active else 1.4))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawRect(b_rect)

                    lbl = f"#{box.track_id} {box.class_name} {box.conf:.2f}"
                    lbl_bg = QRectF(tl.x(), max(dst_y + 2.0, tl.y() - 18.0), len(lbl) * 6.8 + 8.0, 17.0)
                    while any(lbl_bg.intersects(prev_r) for prev_r in placed_lbl_rects):
                        lbl_bg.translate(0.0, -18.0)
                        if lbl_bg.top() < dst_y + 2.0:
                            lbl_bg.moveTop(min(dst_y + dst_h - 19.0, br.y() + 2.0))
                            break
                    placed_lbl_rects.append(lbl_bg)
                    painter.fillRect(lbl_bg, QColor(13, 16, 23, 195))
                    painter.setPen(col)
                    painter.drawText(lbl_bg.adjusted(4, 0, -2, 0), Qt.AlignmentFlag.AlignVCenter, lbl)

            # 2b. 9-Bone Skeleton Wireframe
            if self.show_skeleton:
                for box in ft.boxes:
                    if not box.keypoints:
                        continue
                    is_active = ft.active_target is not None and box.track_id in (
                        ft.active_target.track_id,
                        ft.active_target.track_id - 100_000,
                    )
                    sk_col = QColor("#38bdf8") if is_active else QColor(110, 231, 183, 190)
                    painter.setPen(QPen(sk_col, 1.7 if is_active else 1.2))
                    for b_a, b_b in SKELETON_EDGES:
                        pa = box.keypoints.get(b_a)
                        pb = box.keypoints.get(b_b)
                        if pa is not None and pb is not None:
                            painter.drawLine(to_screen(pa[0], pa[1]), to_screen(pb[0], pb[1]))
                    for b_name, pt in box.keypoints.items():
                        sp = to_screen(pt[0], pt[1])
                        if is_active and ft.nearest_bone == b_name:
                            painter.setPen(Qt.PenStyle.NoPen)
                            painter.setBrush(QColor("#fb7185"))
                            painter.drawEllipse(sp, 3.8, 3.8)
                        else:
                            painter.setPen(Qt.PenStyle.NoPen)
                            painter.setBrush(sk_col)
                            painter.drawEllipse(sp, 2.1, 2.1)

            # 3. Target Vector
            if self.show_vector and ft.active_target is not None:
                p_ch = to_screen(ch_x, ch_y)
                tx, ty_v = ft.active_target.center
                if ft.nearest_bone:
                    for box in ft.boxes:
                        if box.track_id in (ft.active_target.track_id, ft.active_target.track_id - 100_000):
                            if ft.nearest_bone in box.keypoints:
                                tx, ty_v = box.keypoints[ft.nearest_bone][0], box.keypoints[ft.nearest_bone][1]
                            break
                p_tg = to_screen(tx, ty_v)
                vcol = _qcolor_for_severity(ft.active_severity)
                painter.setPen(QPen(vcol, 2.0))
                painter.drawLine(p_ch, p_tg)
                painter.setBrush(vcol)
                painter.drawEllipse(p_tg, 3.5, 3.5)

        # Calibrated Crosshair Reticle
        p_ch = to_screen(ch_x, ch_y)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor("#38bdf8"), 1.6))
        painter.drawLine(QPointF(p_ch.x() - 11, p_ch.y()), QPointF(p_ch.x() - 3, p_ch.y()))
        painter.drawLine(QPointF(p_ch.x() + 3, p_ch.y()), QPointF(p_ch.x() + 11, p_ch.y()))
        painter.drawLine(QPointF(p_ch.x(), p_ch.y() - 11), QPointF(p_ch.x(), p_ch.y() - 3))
        painter.drawLine(QPointF(p_ch.x(), p_ch.y() + 3), QPointF(p_ch.x(), p_ch.y() + 11))

        # 4. Live HUD Banner
        if self.show_hud and ft is not None:
            hud_rect = QRectF(dst_x + 12.0, dst_y + 12.0, min(dst_w - 24.0, 595.0), 34.0)
            path = QPainterPath()
            path.addRoundedRect(hud_rect, 6.0, 6.0)
            painter.fillPath(path, QColor(15, 20, 30, 215))
            painter.setPen(QPen(QColor("#334155"), 1.0))
            painter.drawPath(path)

            eff_d = (
                ft.nearest_bone_dist_px
                if (ft.nearest_bone_dist_px is not None and ft.distance_px is not None and ft.nearest_bone_dist_px < ft.distance_px)
                else ft.distance_px
            )
            dist_s = f"{eff_d:5.1f} px" if eff_d is not None else "  --  px"
            bone_tag = (ft.nearest_bone or "--").upper()[:8]
            hud_text = (
                f"DIST: {dist_s} [{bone_tag}] | VEL: {ft.speed_px_s:5.0f} px/s | "
                f"LOCK: {ft.lock_frames:2d}f | RISK: {self._risk_score}/100"
            )
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#f1f5f9"))
            painter.drawText(hud_rect.adjusted(12, 0, -8, 0), Qt.AlignmentFlag.AlignVCenter, hud_text)

            if ft.active_severity and ft.active_label:
                acol = _qcolor_for_severity(ft.active_severity)
                badge_rect = QRectF(dst_x + 12.0, dst_y + 52.0, 270.0, 26.0)
                painter.fillRect(badge_rect, acol)
                painter.setPen(QColor("#0f172a"))
                painter.drawText(
                    badge_rect.adjusted(10, 0, -6, 0),
                    Qt.AlignmentFlag.AlignVCenter,
                    f"[{ft.active_severity}] {ft.active_label}",
                )

        if zf > 1.01:
            z_rect = QRectF(dst_x + dst_w - 86.0, dst_y + 12.0, 74.0, 24.0)
            painter.fillRect(z_rect, QColor(15, 23, 42, 210))
            painter.setPen(QColor("#38bdf8"))
            painter.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
            painter.drawText(z_rect, Qt.AlignmentFlag.AlignCenter, f"ZOOM {zf:.0f}x")

        painter.restore()
        painter.end()


# ---------------------------------------------------------------------------
# Native HWND Container for libmpv
# ---------------------------------------------------------------------------


class MpvNativeContainer(QWidget):
    """Dedicated opaque native HWND container for ``libmpv`` rendering."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DontCreateNativeAncestors, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NativeWindow, True)
        self.setStyleSheet("background-color: #0d1017;")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)


class _MpvSignalBridge(QObject):
    """Thread-safe signal bridge marshaling libmpv observer callbacks onto the Qt GUI thread."""

    timePosUpdated = Signal(float)
    pauseStateUpdated = Signal(bool)


# ---------------------------------------------------------------------------
# Unified PlayerWidget
# ---------------------------------------------------------------------------


class PlayerWidget(QWidget):
    """Hardware-accelerated ``libmpv`` player with ASS OSD overlays + QPainter frame-step & fallback."""

    positionChanged = Signal(float)  # current timestamp in seconds
    playbackStateChanged = Signal(bool)  # True = playing, False = paused

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._meta: VideoMetadata | None = None
        self._analysis: AnalysisResult | None = None
        self._frame_reader = RandomAccessFrameReader(cache_size=40)

        self._current_time: float = 0.0
        self._is_playing: bool = False
        self._speed: float = 1.0
        self._volume: int = 80
        self._muted: bool = False
        self._crosshair_offset: tuple[int, int] = (0, 0)

        # A-B Loop state
        self.loop_a: float | None = None
        self.loop_b: float | None = None
        self.ab_loop_enabled: bool = False

        # Overlay preferences
        self.show_boxes: bool = True
        self.show_skeleton: bool = True
        self.show_trail: bool = True
        self.show_vector: bool = True
        self.show_hud: bool = True
        self.zoom_factor: float = 1.0

        self._mpv: Any = None
        self._osd_overlay_id: int = 1
        self._last_ass_frame_idx: int = -1
        self._bridge = _MpvSignalBridge(self)
        self._bridge.timePosUpdated.connect(self._on_mpv_time_pos)
        self._bridge.pauseStateUpdated.connect(self._on_mpv_pause_changed)

        # Fallback OpenCV playback timer (used only when libmpv-2.dll is missing)
        self._fallback_timer = QTimer(self)
        self._fallback_timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._fallback_timer.timeout.connect(self._on_fallback_tick)
        self._fallback_wall_t0: float = 0.0
        self._fallback_media_t0: float = 0.0

        self._build_ui()
        self._init_mpv_if_available()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        # Graceful libmpv missing banner (hidden if libmpv loaded cleanly)
        self._fallback_banner = QWidget(self)
        self._fallback_banner.setStyleSheet(
            "background-color: #2a1f0d; border: 1px solid #d97706; border-radius: 5px;"
        )
        b_layout = QHBoxLayout(self._fallback_banner)
        b_layout.setContentsMargins(10, 5, 10, 5)
        b_lbl = QLabel(
            "libmpv-2.dll was not detected on PATH or clipguard/. Running built-in OpenCV + QPainter "
            "playback fallback. See README.md to enable hardware-accelerated libmpv playback."
        )
        b_lbl.setWordWrap(True)
        b_lbl.setStyleSheet("color: #fde68a; border: none; font-size: 11px;")
        btn_hide = QPushButton("Dismiss")
        btn_hide.setFixedWidth(68)
        btn_hide.setStyleSheet(
            "background: #451a03; color: #fde68a; border: 1px solid #b45309; padding: 2px 6px; border-radius: 4px;"
        )
        btn_hide.clicked.connect(self._fallback_banner.hide)
        b_layout.addWidget(b_lbl, 1)
        b_layout.addWidget(btn_hide)
        self._fallback_banner.setVisible(not MPV_AVAILABLE)
        layout.addWidget(self._fallback_banner)

        # Stacked display: Page 0 = libmpv native HWND, Page 1 = QPainter FrameInspectCanvas
        self._stack = QStackedWidget(self)
        self._mpv_surface = MpvNativeContainer(self._stack)
        self._inspect_canvas = FrameInspectCanvas(self._stack)
        self._stack.addWidget(self._mpv_surface)
        self._stack.addWidget(self._inspect_canvas)
        self._stack.setCurrentWidget(self._inspect_canvas)
        layout.addWidget(self._stack, 1)

    def _init_mpv_if_available(self) -> None:
        if not MPV_AVAILABLE or _mpv_module is None:
            return
        from PySide6.QtGui import QGuiApplication

        if QGuiApplication.platformName().lower() in ("offscreen", "minimal"):
            logger.info("Headless Qt platform '%s' detected; using QPainter playback surface.", QGuiApplication.platformName())
            return
        try:
            locale.setlocale(locale.LC_NUMERIC, "C")
            wid = str(int(self._mpv_surface.winId()))
            self._mpv = _mpv_module.MPV(
                wid=wid,
                hwdec="auto-safe",
                vo="gpu",
                keep_open="yes",
                osd_level=1,
                hr_seek="yes",
                loglevel="warn",
            )
            self._mpv.volume = self._volume

            bridge = self._bridge

            @self._mpv.property_observer("time-pos")
            def _time_obs(_name: str, val: float | None) -> None:
                if val is not None:
                    bridge.timePosUpdated.emit(float(val))

            @self._mpv.property_observer("pause")
            def _pause_obs(_name: str, val: bool | None) -> None:
                if val is not None:
                    bridge.pauseStateUpdated.emit(bool(val))

        except Exception as exc:
            logger.warning("Failed to initialize embedded libmpv (%s); falling back to QPainter.", exc)
            self._mpv = None
            self._fallback_banner.show()

    @property
    def using_mpv(self) -> bool:
        return self._mpv is not None

    @property
    def current_time(self) -> float:
        return self._current_time

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def load_video(self, meta: VideoMetadata) -> None:
        """Load a gameplay clip into libmpv (if available) and the random-access frame reader."""
        self.pause()
        self._meta = meta
        self._current_time = 0.0
        self._last_ass_frame_idx = -1
        self.clear_ab_loop()
        self._frame_reader.open(meta.path)

        if self._mpv is not None:
            self._mpv.pause = True
            self._mpv.loadfile(meta.path, "replace")
            self._apply_mpv_zoom()
            self._clear_mpv_osd()

        self._refresh_paused_inspect_surface()
        self.positionChanged.emit(0.0)

    def unload_video(self) -> None:
        """Release open media handles (libmpv + OpenCV) so files can be safely deleted on Windows."""
        self.pause()
        self._meta = None
        self._analysis = None
        self._current_time = 0.0
        self._last_ass_frame_idx = -1
        self.clear_ab_loop()
        self._frame_reader.close()
        if self._mpv is not None:
            try:
                self._clear_mpv_osd()
                self._mpv.command("stop")
            except Exception:
                pass
        self._inspect_canvas.clear_surface()
        self.positionChanged.emit(0.0)

    def set_analysis_result(self, result: AnalysisResult | None) -> None:
        """Attach or clear telemetry overlays and refresh active viewport immediately."""
        self._analysis = result
        self._last_ass_frame_idx = -1
        if self._is_playing and self._mpv is not None:
            self._update_mpv_osd_for_time(self._current_time, force=True)
        else:
            self._refresh_paused_inspect_surface()

    def set_overlay_options(
        self,
        show_boxes: bool,
        show_trail: bool,
        show_vector: bool,
        show_hud: bool,
        zoom_factor: float,
        crosshair_offset: tuple[int, int],
        show_skeleton: bool = True,
    ) -> None:
        """Update viewport overlay toggles, 2x–4x zoom, and crosshair calibration offset."""
        self.show_boxes = show_boxes
        self.show_skeleton = show_skeleton
        self.show_trail = show_trail
        self.show_vector = show_vector
        self.show_hud = show_hud
        self.zoom_factor = zoom_factor
        self._crosshair_offset = crosshair_offset

        self._inspect_canvas.show_boxes = show_boxes
        self._inspect_canvas.show_skeleton = show_skeleton
        self._inspect_canvas.show_trail = show_trail
        self._inspect_canvas.show_vector = show_vector
        self._inspect_canvas.show_hud = show_hud
        self._inspect_canvas.zoom_factor = zoom_factor

        self._apply_mpv_zoom()
        self._last_ass_frame_idx = -1
        if self._is_playing and self._mpv is not None:
            self._update_mpv_osd_for_time(self._current_time, force=True)
        else:
            self._refresh_paused_inspect_surface()

    def _apply_mpv_zoom(self) -> None:
        if self._mpv is None:
            return
        zf = max(1.0, float(self.zoom_factor))
        try:
            self._mpv.video_zoom = math.log2(zf)
            if zf > 1.01 and self._meta is not None:
                self._mpv.video_pan_x = -float(self._crosshair_offset[0]) / max(1.0, float(self._meta.width))
                self._mpv.video_pan_y = -float(self._crosshair_offset[1]) / max(1.0, float(self._meta.height))
            else:
                self._mpv.video_pan_x = 0.0
                self._mpv.video_pan_y = 0.0
        except Exception as exc:
            logger.debug("mpv zoom property update skipped: %s", exc)

    # -----------------------------------------------------------------------
    # Transport Controls
    # -----------------------------------------------------------------------

    def toggle_play_pause(self) -> None:
        if self._meta is None:
            return
        if self._is_playing:
            self.pause()
        else:
            self.play()

    def play(self) -> None:
        if self._meta is None:
            return
        # Restart from 0 (or loop_a) if sitting at EOF
        if self._current_time >= self._meta.duration_sec - (0.5 / max(1.0, self._meta.fps)):
            self.seek(self.loop_a if (self.ab_loop_enabled and self.loop_a is not None) else 0.0)

        self._is_playing = True
        if self._mpv is not None:
            self._stack.setCurrentWidget(self._mpv_surface)
            try:
                self._mpv.command("seek", self._current_time, "absolute+exact")
            except Exception:
                pass
            self._mpv.pause = False
            self._update_mpv_osd_for_time(self._current_time, force=True)
        else:
            self._stack.setCurrentWidget(self._inspect_canvas)
            self._fallback_wall_t0 = time.perf_counter()
            self._fallback_media_t0 = self._current_time
            self._fallback_timer.start(16)

        self.playbackStateChanged.emit(True)

    def pause(self) -> None:
        self._is_playing = False
        self._fallback_timer.stop()
        if self._mpv is not None:
            try:
                self._mpv.pause = True
            except Exception:
                pass
        self._refresh_paused_inspect_surface()
        self.playbackStateChanged.emit(False)

    def seek(self, timestamp_sec: float) -> None:
        if self._meta is None:
            return
        clamped = max(0.0, min(self._meta.duration_sec, float(timestamp_sec)))
        self._current_time = clamped

        if self._mpv is not None:
            try:
                self._mpv.command("seek", clamped, "absolute+exact")
            except Exception:
                pass
            if self._is_playing:
                self._update_mpv_osd_for_time(clamped, force=True)

        if self._is_playing and self._mpv is None:
            self._fallback_wall_t0 = time.perf_counter()
            self._fallback_media_t0 = clamped

        if not self._is_playing or self._mpv is None:
            self._refresh_paused_inspect_surface()

        self.positionChanged.emit(clamped)

    def step_frames(self, delta_frames: int) -> None:
        """Pause playback and step forward/backward by ``delta_frames`` with QPainter overlay."""
        if self._meta is None:
            return
        if self._is_playing:
            self.pause()
        fps = max(1.0, self._meta.fps)
        cur_frame = int(round(self._current_time * fps))
        max_frame = max(0, self._meta.frame_count - 1)
        target_frame = max(0, min(max_frame, cur_frame + int(delta_frames)))
        target_time = target_frame / fps
        self.seek(target_time)

    def set_speed(self, speed: float) -> None:
        self._speed = max(0.05, min(4.0, float(speed)))
        if self._mpv is not None:
            try:
                self._mpv.speed = self._speed
            except Exception:
                pass
        if self._is_playing and self._mpv is None:
            self._fallback_wall_t0 = time.perf_counter()
            self._fallback_media_t0 = self._current_time

    def set_volume(self, volume: int) -> None:
        self._volume = max(0, min(100, int(volume)))
        if self._mpv is not None:
            try:
                self._mpv.volume = self._volume
            except Exception:
                pass

    def set_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if self._mpv is not None:
            try:
                self._mpv.mute = self._muted
            except Exception:
                pass

    # -----------------------------------------------------------------------
    # A-B Loop Controls
    # -----------------------------------------------------------------------

    def set_loop_point_a(self, t: float | None = None) -> float:
        val = self._current_time if t is None else float(t)
        self.loop_a = max(0.0, val)
        if self.loop_b is not None and self.loop_b <= self.loop_a:
            self.loop_b = None
            self.ab_loop_enabled = False
        self._sync_mpv_ab_loop()
        return self.loop_a

    def set_loop_point_b(self, t: float | None = None) -> float:
        val = self._current_time if t is None else float(t)
        if self.loop_a is None:
            self.loop_a = max(0.0, val - 1.5)
        if val <= self.loop_a + 0.05:
            val = self.loop_a + 0.5
        self.loop_b = val
        self.ab_loop_enabled = True
        self._sync_mpv_ab_loop()
        return self.loop_b

    def toggle_ab_loop(self, enabled: bool) -> bool:
        if enabled:
            if self.loop_a is None or self.loop_b is None:
                a = max(0.0, self._current_time - 1.0)
                b = min(self._meta.duration_sec if self._meta else a + 2.0, self._current_time + 1.0)
                self.loop_a = a
                self.loop_b = max(a + 0.2, b)
            self.ab_loop_enabled = True
        else:
            self.ab_loop_enabled = False
        self._sync_mpv_ab_loop()
        return self.ab_loop_enabled

    def clear_ab_loop(self) -> None:
        self.loop_a = None
        self.loop_b = None
        self.ab_loop_enabled = False
        self._sync_mpv_ab_loop()

    def _sync_mpv_ab_loop(self) -> None:
        if self._mpv is None:
            return
        try:
            if self.ab_loop_enabled and self.loop_a is not None and self.loop_b is not None:
                self._mpv.ab_loop_a = self.loop_a
                self._mpv.ab_loop_b = self.loop_b
            else:
                self._mpv.ab_loop_a = "no"
                self._mpv.ab_loop_b = "no"
        except Exception:
            pass

    # -----------------------------------------------------------------------
    # Internal Sync & Overlay Updates
    # -----------------------------------------------------------------------

    def _frame_telemetry_at(self, t_sec: float) -> tuple[int, FrameTelemetry | None, list[FrameTelemetry]]:
        if self._meta is None:
            return 0, None, []
        f_idx = max(0, min(max(0, self._meta.frame_count - 1), int(round(t_sec * self._meta.fps))))
        if self._analysis is None or not self._analysis.frames:
            return f_idx, None, []
        ft = self._analysis.frame_at(f_idx)
        trail = self._analysis.trail_ending_at(f_idx, window=16) if ft is not None else []
        return f_idx, ft, trail

    def _refresh_paused_inspect_surface(self) -> None:
        if self._meta is None:
            self._stack.setCurrentWidget(self._inspect_canvas)
            self._inspect_canvas.clear_surface()
            return

        f_idx, ft, trail = self._frame_telemetry_at(self._current_time)
        rgb = self._frame_reader.read_rgb(f_idx)
        if rgb is not None:
            risk = self._analysis.risk_score if self._analysis is not None else 0
            self._inspect_canvas.set_frame_and_telemetry(
                frame_rgb=rgb,
                telemetry=ft,
                trail_frames=trail,
                risk_score=risk,
                crosshair_offset=self._crosshair_offset,
            )
            self._stack.setCurrentWidget(self._inspect_canvas)
        elif self._mpv is not None:
            # Rare exotic container where OpenCV frame grab failed: stay on mpv surface + ASS overlay
            self._stack.setCurrentWidget(self._mpv_surface)
            self._update_mpv_osd_for_time(self._current_time, force=True)

    def _clear_mpv_osd(self) -> None:
        if self._mpv is None:
            return
        try:
            self._mpv.command("osd-overlay", id=self._osd_overlay_id, format="none", data="")
        except Exception:
            pass

    def _update_mpv_osd_for_time(self, t_sec: float, force: bool = False) -> None:
        if self._mpv is None or self._meta is None:
            return
        if self._analysis is None or not self._analysis.frames:
            self._clear_mpv_osd()
            return
        if not (self.show_boxes or self.show_skeleton or self.show_trail or self.show_vector or self.show_hud):
            self._clear_mpv_osd()
            return

        f_idx, ft, trail = self._frame_telemetry_at(t_sec)
        if not force and f_idx == self._last_ass_frame_idx:
            return
        self._last_ass_frame_idx = f_idx
        if ft is None:
            self._clear_mpv_osd()
            return

        try:
            ass_events = build_ass_overlay_events(
                ft=ft,
                trail_frames=trail,
                risk_score=self._analysis.risk_score,
                show_boxes=self.show_boxes,
                show_trail=self.show_trail,
                show_vector=self.show_vector,
                show_hud=self.show_hud,
                show_skeleton=self.show_skeleton,
            )
            self._mpv.command(
                "osd-overlay",
                id=self._osd_overlay_id,
                format="ass-events",
                data=ass_events,
                res_x=self._meta.width,
                res_y=self._meta.height,
            )
        except Exception as exc:
            logger.debug("mpv OSD update skipped: %s", exc)

    def _on_mpv_time_pos(self, t_sec: float) -> None:
        if self._meta is None or not self._is_playing:
            return
        self._current_time = max(0.0, min(self._meta.duration_sec, t_sec))
        if (
            self.ab_loop_enabled
            and self.loop_a is not None
            and self.loop_b is not None
            and self._current_time > self.loop_b
        ):
            self.seek(self.loop_a)
            return
        if self._is_playing:
            self._update_mpv_osd_for_time(self._current_time)
        self.positionChanged.emit(self._current_time)

    def _on_mpv_pause_changed(self, paused: bool) -> None:
        now_playing = not paused
        if now_playing != self._is_playing:
            self._is_playing = now_playing
            if not now_playing:
                self._refresh_paused_inspect_surface()
            else:
                self._stack.setCurrentWidget(self._mpv_surface)
            self.playbackStateChanged.emit(now_playing)

    def _on_fallback_tick(self) -> None:
        """60 Hz OpenCV playback loop when ``libmpv-2.dll`` is absent."""
        if not self._is_playing or self._meta is None:
            return
        elapsed = time.perf_counter() - self._fallback_wall_t0
        new_t = self._fallback_media_t0 + elapsed * self._speed

        if self.ab_loop_enabled and self.loop_a is not None and self.loop_b is not None and new_t >= self.loop_b:
            self.seek(self.loop_a)
            return

        if new_t >= self._meta.duration_sec:
            self._current_time = self._meta.duration_sec
            self.positionChanged.emit(self._current_time)
            self.pause()
            return

        self._current_time = new_t
        self._refresh_paused_inspect_surface()
        self.positionChanged.emit(self._current_time)

    def shutdown(self) -> None:
        """Cleanly release libmpv and OpenCV file handles on window close."""
        self._fallback_timer.stop()
        self._frame_reader.close()
        if self._mpv is not None:
            try:
                self._clear_mpv_osd()
                self._mpv.terminate()
            except Exception:
                pass
            self._mpv = None
