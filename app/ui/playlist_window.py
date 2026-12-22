"""Pop-out scrollable Clips Playlist window and Long-VOD Timestamp Slice dialog."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont, QImage, QPixmap
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.config import CLIPS_DIR
from app.core.downloader import (
    ClipLibraryItem,
    RemoteClipInfo,
    format_hms,
    parse_timestamp_token,
    scan_clips_folder,
)


def open_folder_in_explorer(folder: Path) -> None:
    """Create ``folder`` if needed and open it in Windows Explorer (or platform file manager)."""
    folder.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(folder.resolve()))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        import subprocess

        subprocess.Popen(["open", str(folder.resolve())])
    else:
        import subprocess

        subprocess.Popen(["xdg-open", str(folder.resolve())])


# ---------------------------------------------------------------------------
# Long-VOD / Long-Video Timestamp Range Dialog
# ---------------------------------------------------------------------------


class VodRangeDialog(QDialog):
    """Visual Storyboard & Gameplay-Aware VOD Slice Picker before downloading."""

    def __init__(self, info: RemoteClipInfo, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("ClipGuard — Select Gameplay Segment to Download")
        self.setMinimumWidth(640)
        self._info = info
        self.selected_range: tuple[float, float] | None = None
        self.download_full: bool = False

        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setSpacing(10)

        hdr = QLabel(
            f"<b>{self._info.platform}</b>  •  <b>{format_hms(self._info.duration_sec)}</b>  •  {self._info.uploader}<br>"
            f"<span style='color:#94a3b8;'>{self._info.title}</span>"
        )
        hdr.setWordWrap(True)
        lay.addWidget(hdr)

        # Low / No Gameplay Warning Banner when storyboard scan detects talking-head / static video
        tiles = self._info.storyboard_tiles or []
        if tiles and self._info.gameplay_ratio < 0.22:
            warn_lbl = QLabel(
                f"⚠  Low FPS Gameplay Detected ({self._info.gameplay_ratio * 100:.0f}% of sampled frames): "
                "This video appears to be mostly talking-head webcam, commentary, or static menus. "
                "Click a green GAMEPLAY thumbnail below if one exists, or Cancel to avoid downloading non-gameplay."
            )
            warn_lbl.setWordWrap(True)
            warn_lbl.setStyleSheet(
                "background-color: #3b1d0a; color: #fde68a; border: 1px solid #d97706; "
                "border-radius: 5px; padding: 8px; font-size: 11px;"
            )
            lay.addWidget(warn_lbl)

        # Visual Clickable Storyboard Filmstrip (if available)
        if tiles:
            strip_lbl = QLabel("Click any preview thumbnail to jump your 30s download window to active gameplay:")
            strip_lbl.setStyleSheet("color: #cbd5e1; font-size: 11px;")
            lay.addWidget(strip_lbl)

            scroll = QScrollArea(self)
            scroll.setWidgetResizable(True)
            scroll.setFixedHeight(138)
            scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            scroll.setStyleSheet("QScrollArea { background: #090d16; border: 1px solid #1e293b; border-radius: 6px; }")

            strip_widget = QWidget(scroll)
            strip_lay = QHBoxLayout(strip_widget)
            strip_lay.setContentsMargins(6, 6, 6, 6)
            strip_lay.setSpacing(8)

            for tile in tiles:
                card = QFrame(strip_widget)
                b_col = "#10b981" if tile.is_gameplay else "#334155"
                bg_col = "#0d281e" if tile.is_gameplay else "#111827"
                card.setStyleSheet(
                    f"QFrame {{ background:{bg_col}; border:1.5px solid {b_col}; border-radius:5px; }}"
                )
                c_lay = QVBoxLayout(card)
                c_lay.setContentsMargins(4, 4, 4, 4)
                c_lay.setSpacing(3)

                img_lbl = QLabel(card)
                img_lbl.setFixedSize(128, 72)
                rgb = tile.thumbnail_rgb
                h, w, ch = rgb.shape
                qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
                img_lbl.setPixmap(QPixmap.fromImage(qimg))
                c_lay.addWidget(img_lbl)

                tag_btn = QPushButton(f"{format_hms(tile.timestamp_sec)} • {tile.label}")
                if tile.is_gameplay:
                    tag_btn.setStyleSheet(
                        "background:#059669; color:#ffffff; border:none; border-radius:3px; padding:2px 4px; font-size:10px; font-weight:700;"
                    )
                else:
                    tag_btn.setStyleSheet(
                        "background:#1e293b; color:#94a3b8; border:none; border-radius:3px; padding:2px 4px; font-size:10px;"
                    )
                tag_btn.clicked.connect(lambda _c=False, ts=tile.timestamp_sec: self._jump_to_tile(ts))
                c_lay.addWidget(tag_btn)
                strip_lay.addWidget(card)

            scroll.setWidget(strip_widget)
            lay.addWidget(scroll)

        # Smart Default Start: 1) explicit ?t= in URL, 2) first detected GAMEPLAY tile, 3) 0.0s
        if self._info.url_timestamp_sec is not None:
            default_start = self._info.url_timestamp_sec
        elif self._info.suggested_gameplay_start_sec is not None:
            default_start = self._info.suggested_gameplay_start_sec
        else:
            default_start = 0.0

        default_start = max(0.0, min(max(0.0, self._info.duration_sec - 5.0), default_start))
        default_end = min(self._info.duration_sec, default_start + 30.0)

        row = QHBoxLayout()
        row.addWidget(QLabel("Start (MM:SS / HH:MM:SS):"))
        self._txt_start = QLineEdit(format_hms(default_start))
        self._txt_start.setFixedWidth(95)
        row.addWidget(self._txt_start)

        row.addSpacing(12)
        row.addWidget(QLabel("End:"))
        self._txt_end = QLineEdit(format_hms(default_end))
        self._txt_end.setFixedWidth(95)
        row.addWidget(self._txt_end)

        row.addSpacing(8)
        for dur_s in (15, 30, 60):
            b_d = QPushButton(f"+{dur_s}s")
            b_d.setFixedWidth(44)
            b_d.clicked.connect(lambda _c=False, d=dur_s: self._set_window_len(float(d)))
            row.addWidget(b_d)
        row.addStretch(1)
        lay.addLayout(row)

        btn_row = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)

        btn_full = QPushButton("Download Full Video")
        btn_full.clicked.connect(self._on_full)

        btn_slice = QPushButton("Download Gameplay Segment")
        btn_slice.setObjectName("PrimaryButton")
        btn_slice.clicked.connect(self._on_slice)

        btn_row.addWidget(btn_cancel)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_full)
        btn_row.addWidget(btn_slice)
        lay.addLayout(btn_row)

    def _jump_to_tile(self, ts: float) -> None:
        s = max(0.0, min(max(0.0, self._info.duration_sec - 5.0), ts))
        e = min(self._info.duration_sec, s + 30.0)
        self._txt_start.setText(format_hms(s))
        self._txt_end.setText(format_hms(e))

    def _set_window_len(self, length_sec: float) -> None:
        s_val = parse_timestamp_token(self._txt_start.text()) or 0.0
        e_val = min(self._info.duration_sec, s_val + length_sec)
        self._txt_end.setText(format_hms(e_val))

    def _on_full(self) -> None:
        self.selected_range = None
        self.download_full = True
        self.accept()

    def _on_slice(self) -> None:
        s_val = parse_timestamp_token(self._txt_start.text())
        e_val = parse_timestamp_token(self._txt_end.text())
        if s_val is None or e_val is None:
            QMessageBox.warning(self, "Invalid Timestamp", "Enter valid Start and End times (e.g. 01:20 or 01:14:05).")
            return
        if e_val <= s_val + 1.0:
            QMessageBox.warning(self, "Invalid Window", "End timestamp must be at least 2 seconds after Start.")
            return
        if self._info.duration_sec > 0:
            e_val = min(self._info.duration_sec, e_val)
        self.selected_range = (max(0.0, s_val), e_val)
        self.download_full = False
        self.accept()


# ---------------------------------------------------------------------------
# Individual Clip Row Card inside Pop-Out Playlist
# ---------------------------------------------------------------------------


def _platform_badge_style(platform: str) -> str:
    p = platform.upper()
    if "YOUTUBE" in p:
        return "background:#450a0a; color:#fca5a5; border:1px solid #991b1b;"
    if "TWITCH" in p:
        return "background:#2e1065; color:#d8b4fe; border:1px solid #6b21a8;"
    if "MEDAL" in p:
        return "background:#422006; color:#fde047; border:1px solid #a16207;"
    return "background:#1e293b; color:#cbd5e1; border:1px solid #334155;"


class _ClipCardWidget(QFrame):
    """Rich single-clip card inside ``PlaylistWindow``."""

    loadClicked = Signal(Path, bool)  # (video_path, auto_analyze)
    deleteClicked = Signal(Path)

    def __init__(self, item: ClipLibraryItem, is_active: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.item = item
        border_col = "#3b82f6" if is_active else "#1e293b"
        bg_col = "#132038" if is_active else "#0f172a"
        self.setStyleSheet(
            f"_ClipCardWidget {{ background-color: {bg_col}; border: 1px solid {border_col}; border-radius: 6px; }}"
        )
        self._build_ui(is_active)

    def _build_ui(self, is_active: bool) -> None:
        row = QHBoxLayout(self)
        row.setContentsMargins(8, 8, 8, 8)
        row.setSpacing(10)

        # 1. 16:9 Thumbnail
        thumb_lbl = QLabel(self)
        thumb_lbl.setFixedSize(112, 63)
        thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_lbl.setStyleSheet("background-color: #090d16; border: 1px solid #1e293b; border-radius: 4px;")
        if self.item.thumbnail_rgb is not None:
            rgb = self.item.thumbnail_rgb
            h, w, ch = rgb.shape
            qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
            thumb_lbl.setPixmap(QPixmap.fromImage(qimg))
        else:
            thumb_lbl.setText("NO PREVIEW")
            thumb_lbl.setStyleSheet("color: #475569; font-size: 9px; background: #090d16; border-radius: 4px;")
        row.addWidget(thumb_lbl)

        # 2. Metadata Column
        meta_col = QVBoxLayout()
        meta_col.setSpacing(3)

        top_line = QHBoxLayout()
        top_line.setSpacing(6)
        plat_lbl = QLabel(self.item.platform)
        plat_lbl.setStyleSheet(
            f"{_platform_badge_style(self.item.platform)} padding: 1px 6px; border-radius: 3px; font-size: 10px; font-weight: 700;"
        )
        top_line.addWidget(plat_lbl)

        if is_active:
            act_lbl = QLabel("LOADED")
            act_lbl.setStyleSheet(
                "background:#1d4ed8; color:#ffffff; padding:1px 6px; border-radius:3px; font-size:10px; font-weight:700;"
            )
            top_line.addWidget(act_lbl)

        title_lbl = QLabel(self.item.title)
        title_lbl.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        title_lbl.setStyleSheet("color: #f1f5f9;")
        title_lbl.setToolTip(f"{self.item.title}\n{self.item.path}")
        top_line.addWidget(title_lbl, 1)
        meta_col.addLayout(top_line)

        chan_prefix = f"{self.item.uploader}  •  " if self.item.uploader else ""
        res_str = f"{self.item.width}x{self.item.height}" if self.item.width > 0 else "video"
        specs_lbl = QLabel(
            f"{chan_prefix}{res_str} @ {self.item.fps:.0f} FPS  •  "
            f"{format_hms(self.item.duration_sec)}  •  {self.item.size_mb:.1f} MB"
        )
        specs_lbl.setStyleSheet("color: #94a3b8; font-family: Consolas; font-size: 11px;")
        meta_col.addWidget(specs_lbl)

        # Cached Risk Score Pill
        risk_row = QHBoxLayout()
        risk_lbl = QLabel()
        if not self.item.analyzed:
            risk_lbl.setText("UNSCANNED")
            risk_lbl.setStyleSheet(
                "background:#1e293b; color:#94a3b8; padding:2px 7px; border-radius:4px; font-size:10px; font-weight:700;"
            )
        elif self.item.risk_score >= 70:
            risk_lbl.setText(
                f"RISK {self.item.risk_score}/100  •  R:{self.item.red_count} O:{self.item.orange_count}"
            )
            risk_lbl.setStyleSheet(
                "background:#3b121d; color:#ff5c77; padding:2px 7px; border-radius:4px; font-size:10px; font-weight:700;"
            )
        elif self.item.risk_score >= 25:
            risk_lbl.setText(
                f"RISK {self.item.risk_score}/100  •  O:{self.item.orange_count} Y:{self.item.yellow_count}"
            )
            risk_lbl.setStyleSheet(
                "background:#3b2610; color:#ffb03a; padding:2px 7px; border-radius:4px; font-size:10px; font-weight:700;"
            )
        else:
            risk_lbl.setText(f"CLEAN {self.item.risk_score}/100")
            risk_lbl.setStyleSheet(
                "background:#0f2e1d; color:#4ade80; padding:2px 7px; border-radius:4px; font-size:10px; font-weight:700;"
            )
        risk_row.addWidget(risk_lbl)
        risk_row.addStretch(1)
        meta_col.addLayout(risk_row)

        row.addLayout(meta_col, 1)

        # 3. Action Buttons
        btn_col = QHBoxLayout()
        btn_col.setSpacing(5)

        btn_load = QPushButton("Load")
        btn_load.setFixedWidth(56)
        btn_load.setToolTip("Open this clip in the ClipGuard player")
        btn_load.clicked.connect(lambda: self.loadClicked.emit(self.item.path, False))
        btn_col.addWidget(btn_load)

        btn_scan = QPushButton("Scan")
        btn_scan.setObjectName("PrimaryButton")
        btn_scan.setFixedWidth(56)
        btn_scan.setToolTip("Load clip and run YOLO + Kinematic Analysis immediately")
        btn_scan.clicked.connect(lambda: self.loadClicked.emit(self.item.path, True))
        btn_col.addWidget(btn_scan)

        btn_del = QPushButton("Del")
        btn_del.setObjectName("DangerButton")
        btn_del.setFixedWidth(44)
        btn_del.setToolTip("Delete clip file from clipguard/clips/")
        btn_del.clicked.connect(lambda: self.deleteClicked.emit(self.item.path))
        btn_col.addWidget(btn_del)

        row.addLayout(btn_col)


# ---------------------------------------------------------------------------
# Pop-Out Scrollable Playlist Window
# ---------------------------------------------------------------------------


class PlaylistWindow(QDialog):
    """Non-modal pop-out scrollable playlist window for ``clipguard/clips/``."""

    clipSelected = Signal(Path, bool)  # (video_path, auto_analyze)
    deleteClipRequested = Signal(Path)

    def __init__(self, clips_dir: Path = CLIPS_DIR, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("ClipGuard — Clips Playlist Queue")
        self.resize(680, 540)
        self.setMinimumSize(540, 340)
        self.clips_dir = Path(clips_dir)
        self._active_video_path: Path | None = None
        self._items: list[ClipLibraryItem] = []

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # Header Bar
        hdr = QHBoxLayout()
        self._lbl_summary = QLabel("Clips Folder: 0 videos")
        self._lbl_summary.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        hdr.addWidget(self._lbl_summary)
        hdr.addStretch(1)

        self._txt_search = QLineEdit(self)
        self._txt_search.setPlaceholderText("Filter by title, channel, platform...")
        self._txt_search.setFixedWidth(220)
        self._txt_search.textChanged.connect(self._rebuild_cards)
        hdr.addWidget(self._txt_search)

        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh_library)
        hdr.addWidget(btn_refresh)

        btn_folder = QPushButton("Open Folder")
        btn_folder.clicked.connect(lambda: open_folder_in_explorer(self.clips_dir))
        hdr.addWidget(btn_folder)
        root.addLayout(hdr)

        # Scrollable Card Container
        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setStyleSheet("QScrollArea { background-color: #0b0f19; border: none; }")

        self._container = QWidget(self._scroll)
        self._container.setStyleSheet("background-color: #0b0f19;")
        self._cards_layout = QVBoxLayout(self._container)
        self._cards_layout.setContentsMargins(2, 2, 4, 2)
        self._cards_layout.setSpacing(6)
        self._cards_layout.setAlignment(Qt.AlignmentFlag.AlignTop)

        self._scroll.setWidget(self._container)
        root.addWidget(self._scroll, 1)

    def set_active_video(self, path: Path | str | None) -> None:
        self._active_video_path = Path(path).resolve() if path else None
        if self.isVisible():
            self._rebuild_cards()

    def refresh_library(self) -> int:
        """Rescan ``clipguard/clips/`` and rebuild scrollable cards. Returns total clip count."""
        self._items = scan_clips_folder(self.clips_dir)
        total_mb = sum(i.size_mb for i in self._items)
        self._lbl_summary.setText(f"Clips Queue: {len(self._items)} clip(s)  •  {total_mb:.1f} MB")
        self._rebuild_cards()
        return len(self._items)

    def _rebuild_cards(self) -> None:
        while self._cards_layout.count():
            child = self._cards_layout.takeAt(0)
            if child.widget() is not None:
                child.widget().deleteLater()

        query = self._txt_search.text().strip().lower()
        shown = 0
        for item in self._items:
            if query:
                haystack = f"{item.title} {item.uploader} {item.platform} {item.path.name}".lower()
                if query not in haystack:
                    continue
            is_act = self._active_video_path is not None and item.path == self._active_video_path
            card = _ClipCardWidget(item, is_active=is_act, parent=self._container)
            card.loadClicked.connect(self.clipSelected.emit)
            card.deleteClicked.connect(self._confirm_delete)
            self._cards_layout.addWidget(card)
            shown += 1

        if shown == 0:
            empty_lbl = QLabel(
                "No matching videos in clipguard/clips/.\n"
                "Paste a YouTube or Twitch link in the top bar to download clips directly into this queue."
            )
            empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            empty_lbl.setStyleSheet("color: #64748b; padding: 36px;")
            empty_lbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
            self._cards_layout.addWidget(empty_lbl)

    def _confirm_delete(self, path: Path) -> None:
        ans = QMessageBox.question(
            self,
            "Delete Clip",
            f"Delete '{path.name}' from clipguard/clips/?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.deleteClipRequested.emit(path)


# ---------------------------------------------------------------------------
# Floating Tooltip / Popover Card with Clip Length Suggestions
# ---------------------------------------------------------------------------


class ClipSuggestionsPopup(QFrame):
    """Floating tooltip popover suggesting optimal clip lengths with 1-click preset pills."""

    presetLengthRequested = Signal(float)  # seconds (<= 0 means Full Video)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("ClipSuggestionsPopup")
        self.setFixedWidth(445)
        self.setStyleSheet(
            """
            QFrame#ClipSuggestionsPopup {
                background-color: #0f172a;
                border: 1.5px solid #10b981;
                border-radius: 8px;
            }
            """
        )
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)

        self._lbl_banner = QLabel("Clip Length Recommendations")
        self._lbl_banner.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
        self._lbl_banner.setStyleSheet("color: #34d399;")
        self._lbl_banner.setWordWrap(True)
        lay.addWidget(self._lbl_banner)

        guide = QLabel(
            "<span style='color:#e2e8f0;'><b>• 10s – 15s (Single Duel / Flick):</b></span> "
            "<span style='color:#94a3b8;'>Fastest YOLO scan (~2–4s); isolates a 1v1 snap.</span><br>"
            "<span style='color:#34d399;'><b>• 30s ★ (Multi-Kill / Execute):</b></span> "
            "<span style='color:#cbd5e1;'>Recommended balance of gunfight + pre/post aim context.</span><br>"
            "<span style='color:#e2e8f0;'><b>• 45s – 60s (Full Round):</b></span> "
            "<span style='color:#94a3b8;'>Covers a full CS2 / Valorant / S&amp;D round cleanly.</span><br>"
            "<span style='color:#fbbf24;'><b>• Avoid &gt; 90s:</b></span> "
            "<span style='color:#94a3b8;'>Idle walking/rotation time slows inference and dilutes Clip Risk Score.</span>"
        )
        guide.setWordWrap(True)
        guide.setStyleSheet("font-size: 11px;")
        lay.addWidget(guide)

        tip = QLabel(
            "Tip: Drag the green [  ] handles on the timeline to resize, or drag the top 'CLIP' pill (or Shift+drag) to slide."
        )
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #64748b; font-size: 10px;")
        lay.addWidget(tip)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(5)
        for sec, label in ((10.0, "10s"), (15.0, "15s"), (30.0, "30s ★"), (45.0, "45s"), (60.0, "60s"), (-1.0, "Full")):
            btn = QPushButton(label)
            if abs(sec - 30.0) < 0.1:
                btn.setStyleSheet(
                    "background:#059669; color:#ffffff; border:1px solid #10b981; border-radius:4px; padding:4px 8px; font-weight:700;"
                )
            else:
                btn.setStyleSheet(
                    "background:#1e293b; color:#e2e8f0; border:1px solid #334155; border-radius:4px; padding:4px 8px; font-weight:600;"
                )
            btn.clicked.connect(lambda _c=False, s=sec: self._pick(s))
            btn_row.addWidget(btn)
        lay.addLayout(btn_row)

    def _pick(self, seconds: float) -> None:
        self.presetLengthRequested.emit(seconds)
        self.hide()

    def show_above_widget(self, anchor: QWidget, header_text: str | None = None) -> None:
        if header_text:
            self._lbl_banner.setText(header_text)
        else:
            self._lbl_banner.setText("Clip Length Recommendations")
        self.adjustSize()
        global_tl = anchor.mapToGlobal(anchor.rect().topLeft())
        x = max(12, global_tl.x() - self.width() + anchor.width())
        y = max(12, global_tl.y() - self.height() - 8)
        self.move(x, y)
        self.show()
        self.raise_()

