"""Synchronized 60 FPS PyQtGraph telemetry chart (Velocity & Distance vs. Time).

Displays Crosshair Velocity (px/s, left axis) and Target Distance (px, right axis)
with colored anomaly markers and a live playhead cursor; clicking or dragging on
the chart seeks the video to that exact timestamp.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import QVBoxLayout, QWidget

from app.core.analyzer import (
    SEVERITY_ORANGE,
    SEVERITY_RED,
    AnalysisResult,
    FlaggedEvent,
)

pg.setConfigOptions(antialias=False, background="#0d121d", foreground="#94a3b8")


class _ClickablePlotWidget(pg.PlotWidget):
    """PlotWidget subclass forwarding left-button clicks and drags as time seeks."""

    timeClicked = Signal(float)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._scrubbing = False

    def _emit_from_pos(self, scene_pos: Any) -> None:
        vb = self.getPlotItem().vb
        if vb.sceneBoundingRect().contains(scene_pos):
            mouse_pt = vb.mapSceneToView(scene_pos)
            self.timeClicked.emit(max(0.0, float(mouse_pt.x())))

    def mousePressEvent(self, ev: Any) -> None:
        if ev.button() == Qt.MouseButton.LeftButton:
            self._scrubbing = True
            self._emit_from_pos(ev.position())
            ev.accept()
            return
        super().mousePressEvent(ev)

    def mouseMoveEvent(self, ev: Any) -> None:
        if self._scrubbing:
            self._emit_from_pos(ev.position())
            ev.accept()
            return
        super().mouseMoveEvent(ev)

    def mouseReleaseEvent(self, ev: Any) -> None:
        if ev.button() == Qt.MouseButton.LeftButton and self._scrubbing:
            self._scrubbing = False
            self._emit_from_pos(ev.position())
            ev.accept()
            return
        super().mouseReleaseEvent(ev)


class TelemetryGraphPanel(QWidget):
    """Synchronized dual-axis PyQtGraph panel plotting Velocity (px/s) and Distance (px)."""

    seekRequested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(165)
        self.setMaximumHeight(235)
        self._duration: float = 10.0
        self._event_lines: list[pg.InfiniteLine] = []

        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self._plot = _ClickablePlotWidget(self)
        self._plot.setMenuEnabled(False)
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.hideButtons()
        self._plot.timeClicked.connect(self._on_time_clicked)

        pi = self._plot.getPlotItem()
        pi.setContentsMargins(6, 6, 6, 4)
        pi.showGrid(x=True, y=True, alpha=0.16)

        axis_font = QFont("Consolas", 8)
        left_ax = pi.getAxis("left")
        left_ax.setLabel("Velocity (px/s)", color="#38bdf8")
        left_ax.setTextPen(pg.mkPen("#38bdf8"))
        left_ax.setTickFont(axis_font)
        left_ax.setWidth(56)

        bot_ax = pi.getAxis("bottom")
        bot_ax.setLabel("Time (s)", color="#94a3b8")
        bot_ax.setTickFont(axis_font)

        # Secondary right axis & ViewBox for Target Distance (px)
        pi.showAxis("right")
        right_ax = pi.getAxis("right")
        right_ax.setLabel("Distance (px)", color="#c084fc")
        right_ax.setTextPen(pg.mkPen("#c084fc"))
        right_ax.setTickFont(axis_font)
        right_ax.setWidth(52)

        self._dist_vb = pg.ViewBox()
        self._dist_vb.setMouseEnabled(x=False, y=False)
        pi.scene().addItem(self._dist_vb)
        right_ax.linkToView(self._dist_vb)
        self._dist_vb.setXLink(pi)
        pi.vb.sigResized.connect(self._sync_secondary_viewbox)

        # Velocity curve (primary ViewBox)
        self._vel_curve = pi.plot(
            [],
            [],
            pen=pg.mkPen(color="#38bdf8", width=1.6),
            clipToView=True,
            autoDownsample=True,
            name="Velocity (px/s)",
        )

        # Distance curve (secondary ViewBox)
        self._dist_curve = pg.PlotCurveItem(
            [],
            [],
            pen=pg.mkPen(color="#c084fc", width=1.5),
            connect="finite",
        )
        self._dist_vb.addItem(self._dist_curve)

        # Synchronized Clip Selection highlight region
        self._clip_region = pg.LinearRegionItem(
            values=(0.0, 0.0),
            orientation="vertical",
            movable=False,
            brush=pg.mkBrush(16, 185, 129, 28),
            pen=pg.mkPen(color="#10b981", width=1.3),
        )
        self._clip_region.setZValue(2)
        self._clip_region.setVisible(False)
        pi.addItem(self._clip_region)

        # Synchronized vertical playhead cursor
        self._playhead = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=False,
            pen=pg.mkPen(color="#f8fafc", width=1.8),
        )
        self._playhead.setZValue(20)
        pi.addItem(self._playhead)

        layout.addWidget(self._plot)
        self._sync_secondary_viewbox()

    def _sync_secondary_viewbox(self) -> None:
        pi = self._plot.getPlotItem()
        self._dist_vb.setGeometry(pi.vb.sceneBoundingRect())
        self._dist_vb.linkedViewChanged(pi.vb, self._dist_vb.XAxis)

    def _on_time_clicked(self, t_sec: float) -> None:
        clamped = max(0.0, min(self._duration, t_sec))
        self.set_playhead(clamped)
        self.seekRequested.emit(clamped)

    def set_duration(self, duration_sec: float) -> None:
        self._duration = max(0.5, float(duration_sec))
        self._plot.setXRange(0.0, self._duration, padding=0.01)

    def set_playhead(self, timestamp_sec: float) -> None:
        self._playhead.setPos(max(0.0, float(timestamp_sec)))

    def clear_telemetry(self) -> None:
        self._vel_curve.setData([], [])
        self._dist_curve.setData([], [])
        self._clear_event_markers()

    def _clear_event_markers(self) -> None:
        pi = self._plot.getPlotItem()
        for ln in self._event_lines:
            pi.removeItem(ln)
        self._event_lines.clear()

    def set_clip_selection(self, start_sec: float, end_sec: float, enabled: bool) -> None:
        """Display or hide the selected clip range shading synchronized with ``TimelineBar``."""
        self._clip_region.setVisible(bool(enabled))
        if enabled:
            self._clip_region.setRegion((float(start_sec), float(end_sec)))

    def set_analysis_result(self, result: AnalysisResult | None, full_duration_sec: float | None = None) -> None:
        """Populate Velocity & Distance curves and flagged anomaly vertical lines."""
        self._clear_event_markers()
        if result is None or not result.frames:
            self.clear_telemetry()
            return

        ts, vel, dist = result.telemetry_arrays()
        max_x = max(float(full_duration_sec or 0.0), float(ts[-1]) if len(ts) else 0.0, result.duration_sec)
        self.set_duration(max_x)

        self._vel_curve.setData(ts, vel)
        self._dist_curve.setData(ts, dist, connect="finite")

        max_vel = float(np.nanmax(vel)) if len(vel) else 1000.0
        self._plot.setYRange(0.0, max(500.0, min(14000.0, max_vel * 1.12)), padding=0.02)

        finite_dist = dist[np.isfinite(dist)]
        max_dist = float(np.max(finite_dist)) if len(finite_dist) else 300.0
        self._dist_vb.setYRange(0.0, max(80.0, max_dist * 1.15), padding=0.02)

        self.refresh_event_markers(result.events)
        self._sync_secondary_viewbox()

    def refresh_event_markers(self, events: list[FlaggedEvent]) -> None:
        """Redraw dashed vertical event lines (updating opacity if marked False Positive)."""
        self._clear_event_markers()
        pi = self._plot.getPlotItem()
        for ev in events:
            is_fp = ev.status == "false_positive"
            if ev.severity == SEVERITY_RED:
                col = QColor(255, 59, 92, 65 if is_fp else 175)
            elif ev.severity == SEVERITY_ORANGE:
                col = QColor(255, 159, 28, 65 if is_fp else 155)
            else:
                col = QColor(255, 209, 102, 55 if is_fp else 130)

            pen = pg.mkPen(color=col, width=1.2, style=Qt.PenStyle.DashLine)
            ln = pg.InfiniteLine(pos=ev.timestamp, angle=90, movable=False, pen=pen)
            ln.setZValue(5)
            pi.addItem(ln)
            self._event_lines.append(ln)
