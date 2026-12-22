"""Custom timeline scrub bar with draggable Clip Start/End handles, severity ticks, and A-B loop."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from app.core.analyzer import SEVERITY_ORANGE, SEVERITY_RED, SEVERITY_YELLOW, FlaggedEvent

MIN_CLIP_LEN_SEC = 2.0


def _format_sec(sec: float) -> str:
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec - mins * 60
    return f"{mins:02d}:{rem:05.2f}"


def clip_length_guidance_hint(length_sec: float) -> str:
    """Return contextual anti-cheat scan duration guidance for tooltips/popups."""
    if length_sec < 6.0:
        return "Very short (<6s) — 10s–15s captures pre-flick context better"
    if length_sec <= 20.0:
        return "Ideal for single duel / flick scan (fast YOLO pass)"
    if length_sec <= 45.0:
        return "Recommended multi-kill / execute window"
    if length_sec <= 75.0:
        return "Full FPS round scan window"
    return "Long window (>75s) — Tip: 15s–60s scans faster & avoids idle-time Risk Score dilution"


class TimelineBar(QWidget):
    """Interactive timeline scrubber with draggable Clip Selection handles and severity ticks."""

    seekRequested = Signal(float)
    clipRangeChanged = Signal(float, float)  # (start_sec, end_sec) emitted live while sliding handles
    longSelectionWarned = Signal(float)  # emitted when user stretches clip window > 90s

    _DRAG_NONE = 0
    _DRAG_PLAYHEAD = 1
    _DRAG_CLIP_START = 2
    _DRAG_CLIP_END = 3
    _DRAG_CLIP_SLIDE = 4

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(44)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        self._duration: float = 0.0
        self._position: float = 0.0
        self._events: list[FlaggedEvent] = []
        self._loop_a: float | None = None
        self._loop_b: float | None = None
        self._loop_enabled: bool = False

        # Draggable Clip Selection state
        self._clip_enabled: bool = False
        self._clip_start: float = 0.0
        self._clip_end: float = 0.0
        self._hover_part: int = self._DRAG_NONE
        self._drag_mode: int = self._DRAG_NONE
        self._slide_offset_sec: float = 0.0
        self._slide_span_sec: float = 0.0

    @property
    def clip_selection_enabled(self) -> bool:
        return self._clip_enabled

    @property
    def clip_range(self) -> tuple[float, float]:
        return (self._clip_start, self._clip_end)

    def set_duration(self, duration_sec: float) -> None:
        self._duration = max(0.0, float(duration_sec))
        if self._clip_end <= 0.0 or self._clip_end > self._duration:
            self._clip_end = self._duration
        self._clip_start = max(0.0, min(self._clip_start, max(0.0, self._clip_end - 0.5)))
        self.update()

    def set_position(self, pos_sec: float) -> None:
        if self._drag_mode != self._DRAG_PLAYHEAD:
            self._position = max(0.0, min(self._duration, float(pos_sec)))
            self.update()

    def set_events(self, events: list[FlaggedEvent]) -> None:
        self._events = list(events)
        self.update()

    def set_ab_loop(self, loop_a: float | None, loop_b: float | None, enabled: bool) -> None:
        self._loop_a = loop_a
        self._loop_b = loop_b
        self._loop_enabled = enabled
        self.update()

    def set_clip_selection(self, start_sec: float, end_sec: float, enabled: bool = True) -> None:
        """Programmatically set ``[start_sec, end_sec]`` and enable/disable clip trim overlay."""
        self._clip_enabled = bool(enabled)
        if self._duration > 0.0:
            min_gap = min(MIN_CLIP_LEN_SEC, self._duration * 0.5)
            s = max(0.0, min(self._duration - min_gap, float(start_sec)))
            e = max(s + min_gap, min(self._duration, float(end_sec)))
            self._clip_start = s
            self._clip_end = e
        else:
            self._clip_start = 0.0
            self._clip_end = 0.0
        self.update()

    def _track_bounds(self) -> tuple[float, float]:
        pad = 14.0
        return pad, max(pad + 1.0, float(self.width()) - pad)

    def _time_to_x(self, t_sec: float) -> float:
        left, right = self._track_bounds()
        if self._duration <= 1e-6:
            return left
        ratio = max(0.0, min(1.0, t_sec / self._duration))
        return left + ratio * (right - left)

    def _x_to_time(self, x_px: float) -> float:
        left, right = self._track_bounds()
        if self._duration <= 1e-6 or right <= left:
            return 0.0
        ratio = max(0.0, min(1.0, (x_px - left) / (right - left)))
        return ratio * self._duration

    def _hit_test(self, x_px: float, y_px: float, modifiers: Qt.KeyboardModifier) -> int:
        if not self._clip_enabled or self._duration <= 0.0:
            return self._DRAG_PLAYHEAD

        sx = self._time_to_x(self._clip_start)
        ex = self._time_to_x(self._clip_end)

        # Grip handle hit tolerance (±9 px; pick closer handle if selection is very narrow)
        d_start = abs(x_px - sx)
        d_end = abs(x_px - ex)
        if d_start <= 9.0 and d_start <= d_end:
            return self._DRAG_CLIP_START
        if d_end <= 9.0:
            return self._DRAG_CLIP_END

        # Top selection banner or Shift+drag inside selected window slides the whole window
        if sx < x_px < ex and (y_px <= 14.0 or bool(modifiers & Qt.KeyboardModifier.ShiftModifier)):
            return self._DRAG_CLIP_SLIDE

        return self._DRAG_PLAYHEAD

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        left, right = self._track_bounds()
        track_w = right - left

        # Outer background
        painter.fillRect(self.rect(), QColor("#111622"))

        # Track groove
        groove_y = h * 0.5 + 1.0
        groove_h = 8.0
        groove_rect = QRectF(left, groove_y, track_w, groove_h)
        groove_path = QPainterPath()
        groove_path.addRoundedRect(groove_rect, 4.0, 4.0)
        painter.fillPath(groove_path, QColor("#1e293b"))

        # Played portion
        play_x = self._time_to_x(self._position)
        if play_x > left + 1.0:
            played_rect = QRectF(left, groove_y, play_x - left, groove_h)
            played_path = QPainterPath()
            played_path.addRoundedRect(played_rect, 4.0, 4.0)
            painter.fillPath(played_path, QColor("#2563eb"))

        # Selected Clip Highlight & Excluded Curtains
        if self._clip_enabled and self._duration > 0.0:
            sx = self._time_to_x(self._clip_start)
            ex = self._time_to_x(self._clip_end)
            sel_w = max(2.0, ex - sx)
            clip_len = max(0.0, self._clip_end - self._clip_start)
            is_long_warn = clip_len > 90.0

            # Dimmed curtains outside selected clip
            if sx > left + 0.5:
                painter.fillRect(QRectF(left, 3.0, sx - left, h - 6.0), QColor(6, 9, 15, 175))
            if ex < right - 0.5:
                painter.fillRect(QRectF(ex, 3.0, right - ex, h - 6.0), QColor(6, 9, 15, 175))

            # Highlighted selected clip zone
            accent_hex = "#f59e0b" if is_long_warn else "#10b981"
            accent_bright = "#fbbf24" if is_long_warn else "#34d399"
            fill_alpha = 68 if self._drag_mode in (self._DRAG_CLIP_START, self._DRAG_CLIP_END, self._DRAG_CLIP_SLIDE) else 46
            fill_col = QColor(245, 158, 11, fill_alpha) if is_long_warn else QColor(16, 185, 129, fill_alpha)

            sel_rect = QRectF(sx, 3.0, sel_w, h - 6.0)
            painter.fillRect(sel_rect, fill_col)

            # Top & bottom selection rails
            painter.setPen(QPen(QColor(accent_hex), 2.0))
            painter.drawLine(QPointF(sx, 3.5), QPointF(ex, 3.5))
            painter.drawLine(QPointF(sx, h - 3.5), QPointF(ex, h - 3.5))

            # Top draggable header pill showing selected clip length
            lbl_txt = f"CLIP {clip_len:.1f}s"
            pill_w = min(sel_w - 8.0, max(58.0, len(lbl_txt) * 6.5 + 12.0))
            if sel_w >= 66.0:
                pill_rect = QRectF(sx + (sel_w - pill_w) * 0.5, 4.0, pill_w, 13.0)
                pill_path = QPainterPath()
                pill_path.addRoundedRect(pill_rect, 3.0, 3.0)
                painter.fillPath(pill_path, QColor(accent_hex))
                painter.setPen(QColor("#061310"))
                painter.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
                painter.drawText(pill_rect, Qt.AlignmentFlag.AlignCenter, lbl_txt)

            # Left [ IN and Right OUT ] Draggable Grip Handles
            for hx, part_id in ((sx, self._DRAG_CLIP_START), (ex, self._DRAG_CLIP_END)):
                active_h = self._hover_part == part_id or self._drag_mode == part_id
                h_col = QColor(accent_bright if active_h else accent_hex)
                handle_rect = QRectF(hx - 4.0, 2.0, 8.0, h - 4.0)
                h_path = QPainterPath()
                h_path.addRoundedRect(handle_rect, 3.0, 3.0)
                painter.fillPath(h_path, h_col)
                painter.setPen(QPen(QColor("#061310"), 1.1))
                painter.drawLine(QPointF(hx - 1.2, h * 0.34), QPointF(hx - 1.2, h * 0.66))
                painter.drawLine(QPointF(hx + 1.2, h * 0.34), QPointF(hx + 1.2, h * 0.66))

        # A-B Loop Highlight Region
        if self._loop_a is not None:
            ax = self._time_to_x(self._loop_a)
            painter.setPen(QPen(QColor("#38bdf8"), 1.8))
            painter.drawLine(QPointF(ax, 5.0), QPointF(ax, h - 5.0))
            if self._loop_b is not None:
                bx = self._time_to_x(self._loop_b)
                fill_col = QColor(56, 189, 248, 50 if self._loop_enabled else 22)
                painter.fillRect(QRectF(min(ax, bx), 5.0, abs(bx - ax), h - 10.0), fill_col)
                painter.drawLine(QPointF(bx, 5.0), QPointF(bx, h - 5.0))

        # Severity vertical tick markers (YELLOW -> ORANGE -> RED so RED paints on top)
        order = {SEVERITY_YELLOW: 0, SEVERITY_ORANGE: 1, SEVERITY_RED: 2}
        for ev in sorted(self._events, key=lambda e: order.get(e.severity, 0)):
            tx = self._time_to_x(ev.timestamp)
            is_fp = ev.status == "false_positive"
            if ev.severity == SEVERITY_RED:
                col = QColor(255, 59, 92, 90 if is_fp else 255)
                y_top, y_bot, pen_w = 5.0, h - 4.0, 2.6
            elif ev.severity == SEVERITY_ORANGE:
                col = QColor(255, 159, 28, 90 if is_fp else 245)
                y_top, y_bot, pen_w = 7.0, h - 6.0, 2.2
            else:
                col = QColor(255, 209, 102, 90 if is_fp else 230)
                y_top, y_bot, pen_w = 9.0, h - 8.0, 1.8

            pen = QPen(col, pen_w)
            if is_fp:
                pen.setStyle(Qt.PenStyle.DotLine)
            painter.setPen(pen)
            painter.drawLine(QPointF(tx, y_top), QPointF(tx, y_bot))

        # Playhead Needle & Handle
        painter.setPen(QPen(QColor("#f8fafc"), 2.0))
        painter.drawLine(QPointF(play_x, 2.0), QPointF(play_x, h - 2.0))
        painter.setBrush(QColor("#38bdf8"))
        painter.setPen(QPen(QColor("#0f172a"), 1.5))
        painter.drawEllipse(QPointF(play_x, groove_y + groove_h * 0.5), 6.0, 6.0)

        if self._duration <= 0.0:
            painter.setPen(QColor("#64748b"))
            painter.setFont(QFont("Segoe UI", 8))
            painter.drawText(QRectF(0, 0, w, h), Qt.AlignmentFlag.AlignCenter, "No video loaded")

        painter.end()

    def _update_cursor_for_part(self, part: int) -> None:
        if part in (self._DRAG_CLIP_START, self._DRAG_CLIP_END):
            self.setCursor(Qt.CursorShape.SizeHorCursor)
        elif part == self._DRAG_CLIP_SLIDE:
            self.setCursor(Qt.CursorShape.SizeAllCursor)
        else:
            self.setCursor(Qt.CursorShape.PointingHandCursor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._duration <= 0.0:
            return
        x = event.position().x()
        y = event.position().y()
        t = self._x_to_time(x)
        mode = self._hit_test(x, y, event.modifiers())
        self._drag_mode = mode
        self._update_cursor_for_part(mode)

        if mode == self._DRAG_CLIP_SLIDE:
            self._slide_offset_sec = t - self._clip_start
            self._slide_span_sec = max(MIN_CLIP_LEN_SEC, self._clip_end - self._clip_start)
        elif mode == self._DRAG_CLIP_START:
            self.seekRequested.emit(self._clip_start)
        elif mode == self._DRAG_CLIP_END:
            self.seekRequested.emit(self._clip_end)
        else:
            self._position = t
            self.seekRequested.emit(t)
        self.update()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._duration <= 0.0:
            return
        x = event.position().x()
        y = event.position().y()
        t = self._x_to_time(x)
        min_gap = min(MIN_CLIP_LEN_SEC, self._duration * 0.5)

        if self._drag_mode == self._DRAG_PLAYHEAD:
            self._position = t
            self.update()
            self.seekRequested.emit(t)
            return

        if self._drag_mode == self._DRAG_CLIP_START:
            new_s = max(0.0, min(self._clip_end - min_gap, t))
            self._clip_start = new_s
            self._position = new_s
            self.update()
            self.clipRangeChanged.emit(self._clip_start, self._clip_end)
            self.seekRequested.emit(new_s)
            self._show_clip_drag_tooltip(event)
            return

        if self._drag_mode == self._DRAG_CLIP_END:
            new_e = max(self._clip_start + min_gap, min(self._duration, t))
            self._clip_end = new_e
            self._position = new_e
            self.update()
            self.clipRangeChanged.emit(self._clip_start, self._clip_end)
            self.seekRequested.emit(new_e)
            self._show_clip_drag_tooltip(event)
            return

        if self._drag_mode == self._DRAG_CLIP_SLIDE:
            new_s = max(0.0, min(self._duration - self._slide_span_sec, t - self._slide_offset_sec))
            new_e = min(self._duration, new_s + self._slide_span_sec)
            self._clip_start = new_s
            self._clip_end = new_e
            self._position = new_s
            self.update()
            self.clipRangeChanged.emit(self._clip_start, self._clip_end)
            self.seekRequested.emit(new_s)
            self._show_clip_drag_tooltip(event)
            return

        # Hover state (not dragging)
        hover = self._hit_test(x, y, event.modifiers())
        if hover != self._hover_part:
            self._hover_part = hover
            self._update_cursor_for_part(hover)
            self.update()

        if hover in (self._DRAG_CLIP_START, self._DRAG_CLIP_END, self._DRAG_CLIP_SLIDE):
            self._show_clip_drag_tooltip(event)
            return

        # Hover tooltip with nearest flagged anomaly if within 7.5 pixels
        tip = _format_sec(t)
        nearest: FlaggedEvent | None = None
        best_px = 7.5
        for ev in self._events:
            dx = abs(self._time_to_x(ev.timestamp) - x)
            if dx <= best_px:
                best_px = dx
                nearest = ev
        if nearest is not None:
            tip = f"{_format_sec(nearest.timestamp)}  [{nearest.severity}] {nearest.label} ({nearest.key_metric})"
        QToolTip.showText(event.globalPosition().toPoint(), tip, self)

    def _show_clip_drag_tooltip(self, event: QMouseEvent) -> None:
        clip_len = max(0.0, self._clip_end - self._clip_start)
        hint = clip_length_guidance_hint(clip_len)
        tip = (
            f"Clip Window: {_format_sec(self._clip_start)} → {_format_sec(self._clip_end)} "
            f"({clip_len:.1f}s)\n{hint}\n"
            f"(Drag [ ] handles to resize • Drag top 'CLIP' pill or Shift+drag to slide)"
        )
        QToolTip.showText(event.globalPosition().toPoint(), tip, self)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self._drag_mode == self._DRAG_NONE:
            return
        prev_mode = self._drag_mode
        self._drag_mode = self._DRAG_NONE
        if prev_mode == self._DRAG_PLAYHEAD:
            t = self._x_to_time(event.position().x())
            self._position = t
            self.seekRequested.emit(t)
        elif prev_mode in (self._DRAG_CLIP_START, self._DRAG_CLIP_END):
            clip_len = self._clip_end - self._clip_start
            if clip_len > 90.0:
                self.longSelectionWarned.emit(clip_len)
        hover = self._hit_test(event.position().x(), event.position().y(), event.modifiers())
        self._hover_part = hover
        self._update_cursor_for_part(hover)
        self.update()

