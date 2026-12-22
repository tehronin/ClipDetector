"""Main 4-zone ClipGuard anti-cheat review-desk window."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PySide6.QtCore import QFileSystemWatcher, QTimer, Qt
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QKeySequence,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSplitter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from app.config import CLIPS_DIR, PRESETS, AppConfig
from app.core.analyzer import (
    SEVERITY_ORANGE,
    SEVERITY_RED,
    SEVERITY_YELLOW,
    AnalysisResult,
    FlaggedEvent,
    KinematicAnalyzer,
    save_inference_cache,
    sidecar_cache_path,
)
from app.core.detector import auto_map_classes, inspect_model_classes
from app.core.downloader import (
    LONG_VOD_THRESHOLD_SEC,
    RemoteClipInfo,
    UrlDownloadWorker,
    UrlProbeWorker,
    count_videos_in_folder,
    is_probable_url,
)
from app.core.exporter import ExportVideoWorker, export_json_report
from app.core.video_io import (
    SUPPORTED_VIDEO_EXTENSIONS,
    AnalysisWorker,
    SubclipSaveWorker,
    VideoMetadata,
    build_synthetic_demo_session,
    extract_video_metadata,
)
from app.mcp.bridge import MCPBridge, cleanup_captured_frames
from app.mcp.server import EmbeddedMCPHttpRunner
from app.ui.player_widget import PlayerWidget
from app.ui.playlist_window import (
    ClipSuggestionsPopup,
    PlaylistWindow,
    VodRangeDialog,
    open_folder_in_explorer,
)
from app.ui.settings_dialog import SettingsDialog
from app.ui.telemetry_graph import TelemetryGraphPanel
from app.ui.timeline_bar import TimelineBar, clip_length_guidance_hint

LONG_VIDEO_CLIP_PROMPT_SEC = 60.0  # Auto-enable Clip Trim + show length guide when loaded video > 60s

logger = logging.getLogger(__name__)


def _fmt_time(sec: float) -> str:
    sec = max(0.0, float(sec))
    m = int(sec // 60)
    s = sec - m * 60
    return f"{m:02d}:{s:05.2f}"


def _dot_icon(hex_color: str, size: int = 10) -> QIcon:
    pix = QPixmap(size, size)
    pix.fill(Qt.GlobalColor.transparent)
    from PySide6.QtGui import QPainter

    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setBrush(QColor(hex_color))
    p.setPen(Qt.PenStyle.NoPen)
    p.drawEllipse(1, 1, size - 2, size - 2)
    p.end()
    return QIcon(pix)


class MainWindow(QMainWindow):
    """4-zone desktop anti-cheat review desk for FPS gameplay clips."""

    def __init__(
        self,
        config: AppConfig,
        start_mcp: bool | None = None,
        mcp_port: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        if mcp_port is not None:
            self.config.mcp_port = max(1024, min(65535, int(mcp_port)))
        self._video_meta: VideoMetadata | None = None
        self._analysis: AnalysisResult | None = None
        self._worker: AnalysisWorker | None = None
        self._export_worker: ExportVideoWorker | None = None
        self._probe_worker: UrlProbeWorker | None = None
        self._download_worker: UrlDownloadWorker | None = None
        self._subclip_worker: SubclipSaveWorker | None = None
        self._playlist_win: PlaylistWindow | None = None
        self._clip_tips_popup: ClipSuggestionsPopup | None = None
        self._active_filter: str = "ALL"
        self._visible_events: list[FlaggedEvent] = []
        self._selected_event: FlaggedEvent | None = None

        CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        self._clips_watcher = QFileSystemWatcher([str(CLIPS_DIR)], self)
        self._clips_watcher.directoryChanged.connect(self._sync_clips_folder_state)

        self.setWindowTitle("ClipGuard — FPS Anti-Cheat Review Desk")
        self.resize(1460, 920)
        self.setMinimumSize(1120, 740)
        self.setAcceptDrops(True)

        self._build_ui()
        self._bind_shortcuts()
        self._sync_model_badge()
        self._sync_overlay_preferences()
        self._sync_clips_folder_state()

        # Embedded Streamable HTTP MCP bridge & background server (127.0.0.1:<port>/mcp)
        self._mcp_bridge = MCPBridge(self)
        self._mcp_runner = EmbeddedMCPHttpRunner(self._mcp_bridge, port=self.config.mcp_port)
        should_start_mcp = self.config.mcp_enabled if start_mcp is None else bool(start_mcp)
        if should_start_mcp:
            self._mcp_runner.start(port=self.config.mcp_port)
        self._refresh_mcp_pill()

    # -----------------------------------------------------------------------
    # UI Construction (4 Zones)
    # -----------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # Zone 1: Top Action Bar
        root.addWidget(self._build_top_action_bar())

        # Middle Splitter: Zone 2 (Center Video Viewport) + Zone 3 (Right Inspector Sidebar)
        mid_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        mid_splitter.setChildrenCollapsible(False)
        mid_splitter.addWidget(self._build_center_viewport())
        mid_splitter.addWidget(self._build_right_inspector())
        mid_splitter.setStretchFactor(0, 3)
        mid_splitter.setStretchFactor(1, 1)
        mid_splitter.setSizes([1050, 380])
        root.addWidget(mid_splitter, 1)

        # Zone 4: Bottom Transport + Timeline Scrubber + Synchronized PyQtGraph
        root.addWidget(self._build_bottom_transport_and_telemetry())

    def _build_top_action_bar(self) -> QFrame:
        bar = QFrame(self)
        bar.setObjectName("TopBar")
        outer = QVBoxLayout(bar)
        outer.setContentsMargins(10, 7, 10, 7)
        outer.setSpacing(6)

        # Row 1: Local clip, Clips folder/playlist, Model, Presets, Analyze & Export
        lay = QHBoxLayout()
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)

        self._btn_open_video = QPushButton("Open Clip")
        self._btn_open_video.setToolTip(
            "Load a YouTube/Twitch/local FPS clip (.mp4, .webm, .mkv, .avi, .mov) or drag & drop anywhere"
        )
        self._btn_open_video.clicked.connect(self._on_pick_video)
        lay.addWidget(self._btn_open_video)

        self._lbl_video_name = QLabel("Drop clip (.mp4/.webm/.mkv/.mov)")
        self._lbl_video_name.setObjectName("BadgeLabel")
        self._lbl_video_name.setMinimumWidth(155)
        self._lbl_video_name.setMaximumWidth(235)
        lay.addWidget(self._lbl_video_name)

        self._btn_open_clips_dir = QPushButton("Clips Folder")
        self._btn_open_clips_dir.setToolTip(f"Open project clips folder in Explorer ({CLIPS_DIR})")
        self._btn_open_clips_dir.clicked.connect(lambda: open_folder_in_explorer(CLIPS_DIR))
        lay.addWidget(self._btn_open_clips_dir)

        self._btn_playlist = QPushButton("Playlist (0)")
        self._btn_playlist.setToolTip("Open pop-out scrollable Clips Playlist queue")
        self._btn_playlist.clicked.connect(self._on_open_playlist_window)
        self._btn_playlist.setVisible(False)
        lay.addWidget(self._btn_playlist)

        lay.addWidget(self._vsep())

        # Model selector
        self._lbl_model_name = QLabel("Model: None")
        self._lbl_model_name.setObjectName("BadgeLabel")
        self._lbl_model_name.setMinimumWidth(140)
        self._lbl_model_name.setMaximumWidth(210)
        lay.addWidget(self._lbl_model_name)

        self._btn_pick_model = QPushButton("Model...")
        self._btn_pick_model.setToolTip("Select YOLOv8 .pt or .onnx weights (e.g. sunxds_0.2.1_640.pt)")
        self._btn_pick_model.clicked.connect(self._on_pick_model)
        lay.addWidget(self._btn_pick_model)

        lay.addWidget(self._vsep())

        # Preset dropdown + Settings gear
        lay.addWidget(QLabel("Preset:"))
        self._cmb_preset = QComboBox(self)
        self._cmb_preset.addItems(["Strict", "Balanced", "Lenient", "Custom"])
        self._cmb_preset.setCurrentText(
            self.config.preset if self.config.preset in ("Strict", "Balanced", "Lenient", "Custom") else "Balanced"
        )
        self._cmb_preset.currentTextChanged.connect(self._on_preset_changed)
        lay.addWidget(self._cmb_preset)

        self._btn_settings = QPushButton("Settings")
        self._btn_settings.setToolTip("Configure heuristic sliders, crosshair X/Y offset, and YOLO class mapping")
        self._btn_settings.clicked.connect(self._on_open_settings)
        lay.addWidget(self._btn_settings)

        lay.addStretch(1)

        # Progress bar + status
        self._progress = QProgressBar(self)
        self._progress.setFixedWidth(180)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setVisible(False)
        lay.addWidget(self._progress)

        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet("color: #94a3b8; font-size: 11px;")
        lay.addWidget(self._lbl_status)

        # Embedded MCP Server Status Pill (clickable menu: Copy URL / Copy .mcp.json / Toggle On-Off)
        self._btn_mcp_pill = QToolButton(self)
        self._btn_mcp_pill.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._btn_mcp_pill.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        mcp_menu = QMenu(self._btn_mcp_pill)
        self._act_mcp_copy_url = QAction("Copy MCP Endpoint URL", self)
        self._act_mcp_copy_url.triggered.connect(self._on_copy_mcp_url)
        self._act_mcp_copy_json = QAction("Copy .mcp.json Config Snippet", self)
        self._act_mcp_copy_json.triggered.connect(self._on_copy_mcp_json)
        self._act_mcp_toggle = QAction("Toggle MCP Server", self)
        self._act_mcp_toggle.triggered.connect(self._on_toggle_mcp_server)
        mcp_menu.addAction(self._act_mcp_copy_url)
        mcp_menu.addAction(self._act_mcp_copy_json)
        mcp_menu.addSeparator()
        mcp_menu.addAction(self._act_mcp_toggle)
        self._btn_mcp_pill.setMenu(mcp_menu)
        lay.addWidget(self._btn_mcp_pill)

        # Synthetic Demo button
        self._btn_demo = QPushButton("Demo")
        self._btn_demo.setToolTip("Generate & load a 60 FPS synthetic clip + anomalies to test all features immediately")
        self._btn_demo.clicked.connect(self._on_load_synthetic_demo)
        lay.addWidget(self._btn_demo)

        # Primary [Analyze] + [Cancel]
        self._btn_analyze = QPushButton("Analyze")
        self._btn_analyze.setObjectName("PrimaryButton")
        self._btn_analyze.clicked.connect(lambda: self._start_analysis(force_reanalyze=False))
        lay.addWidget(self._btn_analyze)

        self._btn_cancel = QPushButton("Cancel")
        self._btn_cancel.setObjectName("DangerButton")
        self._btn_cancel.setVisible(False)
        self._btn_cancel.clicked.connect(self._on_cancel_background_job)
        lay.addWidget(self._btn_cancel)

        # [Export] Menu Button
        self._btn_export = QToolButton(self)
        self._btn_export.setText("Export  ")
        self._btn_export.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        exp_menu = QMenu(self._btn_export)
        act_json = QAction("Export JSON Report...", self)
        act_json.triggered.connect(self._on_export_json)
        act_mp4_hi = QAction("Export Annotated Highlight MP4...", self)
        act_mp4_hi.triggered.connect(lambda: self._on_export_mp4(highlights_only=True))
        act_mp4_full = QAction("Export Full Annotated Clip MP4...", self)
        act_mp4_full.triggered.connect(lambda: self._on_export_mp4(highlights_only=False))
        exp_menu.addAction(act_json)
        exp_menu.addSeparator()
        exp_menu.addAction(act_mp4_hi)
        exp_menu.addAction(act_mp4_full)
        self._btn_export.setMenu(exp_menu)
        lay.addWidget(self._btn_export)
        outer.addLayout(lay)

        # Row 2: Compact Stream URL Fetcher (YouTube / Twitch / Medal / Streamable -> clipguard/clips/)
        url_row = QHBoxLayout()
        url_row.setContentsMargins(0, 0, 0, 0)
        url_row.setSpacing(8)

        url_lbl = QLabel("Stream URL:")
        url_lbl.setStyleSheet("color: #94a3b8; font-weight: 600;")
        url_row.addWidget(url_lbl)

        self._txt_stream_url = QLineEdit(self)
        self._txt_stream_url.setPlaceholderText(
            "Paste YouTube, Twitch Clip/VOD, Medal.tv, or Streamable URL (supports ?t= timestamps)..."
        )
        self._txt_stream_url.returnPressed.connect(self._on_fetch_stream_url)
        url_row.addWidget(self._txt_stream_url, 1)

        url_row.addWidget(QLabel("Scan Size:"))
        self._cmb_dl_quality = QComboBox(self)
        self._cmb_dl_quality.addItem("720p60 (Fast Scan)", "720p60")
        self._cmb_dl_quality.addItem("1080p60 (Precision)", "1080p60")
        idx_q = 1 if "1080" in self.config.download_quality else 0
        self._cmb_dl_quality.setCurrentIndex(idx_q)
        self._cmb_dl_quality.setToolTip(
            "720p60 matches YOLOv8's 640px input tensor at ~2.5x smaller file size; "
            "use 1080p60 for tiny long-range heads or heavy stream compression."
        )
        self._cmb_dl_quality.currentIndexChanged.connect(self._on_dl_quality_changed)
        url_row.addWidget(self._cmb_dl_quality)

        self._btn_fetch_url = QPushButton("Fetch Clip")
        self._btn_fetch_url.setObjectName("PrimaryButton")
        self._btn_fetch_url.setToolTip("Download 60 FPS stream into clipguard/clips/ and load into player")
        self._btn_fetch_url.clicked.connect(self._on_fetch_stream_url)
        url_row.addWidget(self._btn_fetch_url)

        outer.addLayout(url_row)
        return bar

    def _build_center_viewport(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("ViewportCard")
        vbox = QVBoxLayout(panel)
        vbox.setContentsMargins(8, 6, 8, 8)
        vbox.setSpacing(6)

        # Compact Overlay Toolbar above video (never stacked over native HWND)
        ov_bar = QHBoxLayout()
        ov_bar.setContentsMargins(2, 0, 2, 0)
        ov_bar.setSpacing(14)

        lbl_ov = QLabel("OVERLAYS:")
        lbl_ov.setStyleSheet("color: #64748b; font-weight: 700; font-size: 11px;")
        ov_bar.addWidget(lbl_ov)

        self._chk_boxes = QCheckBox("Boxes")
        self._chk_boxes.setChecked(self.config.show_boxes)
        self._chk_boxes.toggled.connect(self._on_overlay_toggled)
        ov_bar.addWidget(self._chk_boxes)

        self._chk_skeleton = QCheckBox("Skeleton")
        self._chk_skeleton.setToolTip("Render 9-bone enemy skeleton & highlight closest targeted joint")
        self._chk_skeleton.setChecked(self.config.show_skeleton)
        self._chk_skeleton.toggled.connect(self._on_overlay_toggled)
        ov_bar.addWidget(self._chk_skeleton)

        self._chk_trail = QCheckBox("Aim Trail")
        self._chk_trail.setChecked(self.config.show_trail)
        self._chk_trail.toggled.connect(self._on_overlay_toggled)
        ov_bar.addWidget(self._chk_trail)

        self._chk_vector = QCheckBox("Target Vector")
        self._chk_vector.setChecked(self.config.show_vector)
        self._chk_vector.toggled.connect(self._on_overlay_toggled)
        ov_bar.addWidget(self._chk_vector)

        self._chk_hud = QCheckBox("Live HUD")
        self._chk_hud.setChecked(self.config.show_hud)
        self._chk_hud.toggled.connect(self._on_overlay_toggled)
        ov_bar.addWidget(self._chk_hud)

        ov_bar.addStretch(1)

        lbl_zm = QLabel("CENTER ZOOM:")
        lbl_zm.setStyleSheet("color: #64748b; font-weight: 700; font-size: 11px;")
        ov_bar.addWidget(lbl_zm)

        self._zoom_group = QButtonGroup(self)
        self._zoom_group.setExclusive(True)
        for zf, txt in ((1.0, "1x"), (2.0, "2x"), (4.0, "4x")):
            btn = QPushButton(txt)
            btn.setCheckable(True)
            btn.setObjectName("PillButton")
            btn.setFixedWidth(40)
            if abs(self.config.zoom_factor - zf) < 0.1:
                btn.setChecked(True)
            btn.clicked.connect(lambda _c=False, z=zf: self._on_zoom_selected(z))
            self._zoom_group.addButton(btn)
            ov_bar.addWidget(btn)

        vbox.addLayout(ov_bar)

        self._player = PlayerWidget(panel)
        self._player.positionChanged.connect(self._on_player_position_changed)
        self._player.playbackStateChanged.connect(self._on_player_state_changed)
        vbox.addWidget(self._player, 1)
        return panel

    def _build_right_inspector(self) -> QFrame:
        sidebar = QFrame(self)
        sidebar.setObjectName("InspectorPanel")
        sidebar.setMinimumWidth(335)
        sidebar.setMaximumWidth(460)
        vbox = QVBoxLayout(sidebar)
        vbox.setContentsMargins(10, 10, 10, 10)
        vbox.setSpacing(10)

        # 1. Clip Summary Card
        summary = QFrame(sidebar)
        summary.setObjectName("SummaryCard")
        s_lay = QVBoxLayout(summary)
        s_lay.setContentsMargins(12, 10, 12, 10)
        s_lay.setSpacing(6)

        top_row = QHBoxLayout()
        title = QLabel("CLIP RISK SCORE")
        title.setStyleSheet("color: #94a3b8; font-weight: 700; font-size: 11px; letter-spacing: 0.5px;")
        top_row.addWidget(title)
        top_row.addStretch(1)
        self._lbl_risk_tier = QLabel("UNANALYZED")
        self._lbl_risk_tier.setStyleSheet("color: #64748b; font-weight: 700; font-size: 11px;")
        top_row.addWidget(self._lbl_risk_tier)
        s_lay.addLayout(top_row)

        self._lbl_risk_score = QLabel("-- / 100")
        self._lbl_risk_score.setFont(QFont("Segoe UI", 24, QFont.Weight.Bold))
        self._lbl_risk_score.setStyleSheet("color: #e2e8f0;")
        s_lay.addWidget(self._lbl_risk_score)

        counts_row = QHBoxLayout()
        self._lbl_cnt_red = QLabel("RED: 0")
        self._lbl_cnt_red.setStyleSheet(
            "background: #3b121d; color: #ff5c77; padding: 3px 8px; border-radius: 4px; font-weight: 700;"
        )
        self._lbl_cnt_ora = QLabel("ORANGE: 0")
        self._lbl_cnt_ora.setStyleSheet(
            "background: #3b2610; color: #ffb03a; padding: 3px 8px; border-radius: 4px; font-weight: 700;"
        )
        self._lbl_cnt_yel = QLabel("YELLOW: 0")
        self._lbl_cnt_yel.setStyleSheet(
            "background: #363012; color: #ffe07d; padding: 3px 8px; border-radius: 4px; font-weight: 700;"
        )
        counts_row.addWidget(self._lbl_cnt_red)
        counts_row.addWidget(self._lbl_cnt_ora)
        counts_row.addWidget(self._lbl_cnt_yel)
        counts_row.addStretch(1)
        s_lay.addLayout(counts_row)

        self._lbl_clip_meta = QLabel("No clip loaded")
        self._lbl_clip_meta.setStyleSheet("color: #94a3b8; font-family: Consolas; font-size: 11px;")
        s_lay.addWidget(self._lbl_clip_meta)

        self._lbl_behavior_profile = QLabel("Legitbot / Flick Profile: Run Analyze to measure graze & bone stats")
        self._lbl_behavior_profile.setWordWrap(True)
        self._lbl_behavior_profile.setStyleSheet(
            "color: #cbd5e1; background: #0f172a; border: 1px solid #1e293b; "
            "border-radius: 5px; padding: 6px 8px; font-family: Consolas; font-size: 10.5px;"
        )
        s_lay.addWidget(self._lbl_behavior_profile)
        vbox.addWidget(summary)

        # 2. Filter Pills
        flt_row = QHBoxLayout()
        flt_row.setSpacing(6)
        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)
        for key, label in (("ALL", "All"), (SEVERITY_RED, "Red"), (SEVERITY_ORANGE, "Orange"), (SEVERITY_YELLOW, "Yellow")):
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setObjectName("PillButton")
            if key == "ALL":
                btn.setChecked(True)
            btn.clicked.connect(lambda _c=False, k=key: self._set_event_filter(k))
            self._filter_group.addButton(btn)
            flt_row.addWidget(btn)
        flt_row.addStretch(1)
        vbox.addLayout(flt_row)

        # 3. Flagged Events List
        self._event_list = QListWidget(sidebar)
        self._event_list.setSpacing(3)
        self._event_list.itemClicked.connect(self._on_event_item_clicked)
        self._event_list.currentItemChanged.connect(self._on_current_event_changed)
        vbox.addWidget(self._event_list, 1)

        # 4. Per-Event Reviewer Controls
        rev_card = QFrame(sidebar)
        rev_card.setObjectName("SummaryCard")
        r_lay = QVBoxLayout(rev_card)
        r_lay.setContentsMargins(10, 8, 10, 8)
        r_lay.setSpacing(6)

        self._lbl_selected_event = QLabel("Select a flagged event to review (seeks -1.5s @ 0.25x)")
        self._lbl_selected_event.setStyleSheet("color: #94a3b8; font-size: 11px;")
        self._lbl_selected_event.setWordWrap(True)
        r_lay.addWidget(self._lbl_selected_event)

        act_row = QHBoxLayout()
        self._btn_confirm = QPushButton("Confirm")
        self._btn_confirm.setCheckable(True)
        self._btn_confirm.clicked.connect(self._on_confirm_event)
        self._btn_fp = QPushButton("False Positive")
        self._btn_fp.setCheckable(True)
        self._btn_fp.clicked.connect(self._on_mark_false_positive)
        act_row.addWidget(self._btn_confirm)
        act_row.addWidget(self._btn_fp)
        r_lay.addLayout(act_row)

        self._txt_note = QLineEdit(rev_card)
        self._txt_note.setPlaceholderText("Reviewer note (saved automatically)...")
        self._txt_note.textEdited.connect(self._on_note_edited)
        r_lay.addWidget(self._txt_note)

        self._set_reviewer_controls_enabled(False)
        vbox.addWidget(rev_card)
        return sidebar

    def _build_bottom_transport_and_telemetry(self) -> QFrame:
        zone = QFrame(self)
        zone.setObjectName("BottomPanel")
        vbox = QVBoxLayout(zone)
        vbox.setContentsMargins(10, 6, 10, 6)
        vbox.setSpacing(6)

        # Transport Row
        t_row = QHBoxLayout()
        t_row.setSpacing(6)

        self._btn_prev_flag = QPushButton("|<")
        self._btn_prev_flag.setFixedWidth(36)
        self._btn_prev_flag.setToolTip("Previous Flagged Event (Up Arrow)")
        self._btn_prev_flag.clicked.connect(lambda: self._jump_relative_flag(-1))
        t_row.addWidget(self._btn_prev_flag)

        self._btn_step_back = QPushButton("<1f")
        self._btn_step_back.setFixedWidth(42)
        self._btn_step_back.setToolTip("Step Backward 1 Frame (Left / ,)")
        self._btn_step_back.clicked.connect(lambda: self._player.step_frames(-1))
        t_row.addWidget(self._btn_step_back)

        self._btn_play = QPushButton("Play")
        self._btn_play.setFixedWidth(68)
        self._btn_play.setObjectName("PrimaryButton")
        self._btn_play.setToolTip("Play / Pause (Space)")
        self._btn_play.clicked.connect(self._player.toggle_play_pause)
        t_row.addWidget(self._btn_play)

        self._btn_step_fwd = QPushButton("1f>")
        self._btn_step_fwd.setFixedWidth(42)
        self._btn_step_fwd.setToolTip("Step Forward 1 Frame (Right / .)")
        self._btn_step_fwd.clicked.connect(lambda: self._player.step_frames(1))
        t_row.addWidget(self._btn_step_fwd)

        self._btn_next_flag = QPushButton(">|")
        self._btn_next_flag.setFixedWidth(36)
        self._btn_next_flag.setToolTip("Next Flagged Event (Down Arrow)")
        self._btn_next_flag.clicked.connect(lambda: self._jump_relative_flag(1))
        t_row.addWidget(self._btn_next_flag)

        t_row.addSpacing(8)
        self._lbl_timestamp = QLabel("00:00.00 / 00:00.00  [F 0]")
        self._lbl_timestamp.setStyleSheet("font-family: Consolas; font-size: 12px; color: #e2e8f0;")
        t_row.addWidget(self._lbl_timestamp)

        t_row.addStretch(1)

        # Speed Pills
        t_row.addWidget(QLabel("Speed:"))
        self._speed_buttons: dict[float, QPushButton] = {}
        self._speed_group = QButtonGroup(self)
        self._speed_group.setExclusive(True)
        for spd in (0.1, 0.25, 0.5, 1.0, 2.0):
            txt = f"{spd:g}x"
            btn = QPushButton(txt)
            btn.setCheckable(True)
            btn.setObjectName("PillButton")
            btn.setFixedWidth(54)
            if abs(spd - 1.0) < 1e-3:
                btn.setChecked(True)
            btn.clicked.connect(lambda _c=False, s=spd: self._set_playback_speed(s))
            self._speed_group.addButton(btn)
            self._speed_buttons[spd] = btn
            t_row.addWidget(btn)

        t_row.addWidget(self._vsep())

        # A-B Loop Controls
        btn_set_a = QPushButton("[ A")
        btn_set_a.setFixedWidth(36)
        btn_set_a.setToolTip("Set Loop Start A ('[')")
        btn_set_a.clicked.connect(self._on_set_loop_a)
        t_row.addWidget(btn_set_a)

        btn_set_b = QPushButton("B ]")
        btn_set_b.setFixedWidth(36)
        btn_set_b.setToolTip("Set Loop End B (']')")
        btn_set_b.clicked.connect(self._on_set_loop_b)
        t_row.addWidget(btn_set_b)

        self._btn_ab_loop = QPushButton("A-B Loop")
        self._btn_ab_loop.setCheckable(True)
        self._btn_ab_loop.setObjectName("PillButton")
        self._btn_ab_loop.toggled.connect(self._on_toggle_ab_loop)
        t_row.addWidget(self._btn_ab_loop)

        t_row.addWidget(self._vsep())

        # Mute & Volume
        self._btn_mute = QPushButton("Vol")
        self._btn_mute.setCheckable(True)
        self._btn_mute.setFixedWidth(42)
        self._btn_mute.toggled.connect(self._on_mute_toggled)
        t_row.addWidget(self._btn_mute)

        self._sld_vol = QSlider(Qt.Orientation.Horizontal, self)
        self._sld_vol.setRange(0, 100)
        self._sld_vol.setValue(80)
        self._sld_vol.setFixedWidth(85)
        self._sld_vol.valueChanged.connect(self._player.set_volume)
        t_row.addWidget(self._sld_vol)

        vbox.addLayout(t_row)

        # Clip Selection / Trim Strip (draggable Start & End handles on TimelineBar below)
        c_row = QHBoxLayout()
        c_row.setSpacing(6)

        self._btn_clip_trim = QPushButton("Clip Trim")
        self._btn_clip_trim.setCheckable(True)
        self._btn_clip_trim.setToolTip(
            "Enable draggable [ IN / OUT ] selection handles on the timeline so Analyze scans only the chosen clip"
        )
        self._btn_clip_trim.setStyleSheet(
            "QPushButton:checked { background-color: #059669; color: #ffffff; border: 1px solid #10b981; }"
        )
        self._btn_clip_trim.toggled.connect(self._on_clip_trim_toggled)
        c_row.addWidget(self._btn_clip_trim)

        self._btn_clip_in = QPushButton("[ Set In")
        self._btn_clip_in.setFixedWidth(62)
        self._btn_clip_in.setToolTip("Set Clip Start (IN) to current playhead")
        self._btn_clip_in.clicked.connect(self._on_set_clip_in_at_playhead)
        c_row.addWidget(self._btn_clip_in)

        self._btn_clip_out = QPushButton("Set Out ]")
        self._btn_clip_out.setFixedWidth(68)
        self._btn_clip_out.setToolTip("Set Clip End (OUT) to current playhead")
        self._btn_clip_out.clicked.connect(self._on_set_clip_out_at_playhead)
        c_row.addWidget(self._btn_clip_out)

        self._lbl_clip_range = QLabel("Full Video")
        self._lbl_clip_range.setStyleSheet("font-family: Consolas; font-size: 11px; color: #34d399; font-weight: 700;")
        c_row.addWidget(self._lbl_clip_range)

        self._lbl_clip_hint = QLabel("")
        self._lbl_clip_hint.setStyleSheet("color: #94a3b8; font-size: 11px;")
        c_row.addWidget(self._lbl_clip_hint)

        c_row.addStretch(1)

        c_row.addWidget(QLabel("Quick Length:"))
        for sec_p, lbl_p in ((15.0, "15s"), (30.0, "30s"), (60.0, "60s"), (-1.0, "Full")):
            b_len = QPushButton(lbl_p)
            b_len.setFixedWidth(42)
            b_len.setToolTip(
                "Select entire video" if sec_p < 0 else f"Set a {sec_p:.0f}s clip window around current playhead/start"
            )
            b_len.clicked.connect(lambda _c=False, s=sec_p: self._apply_clip_length_preset(s))
            c_row.addWidget(b_len)

        self._btn_clip_tips = QPushButton("Length Tips ?")
        self._btn_clip_tips.setToolTip("Show recommended anti-cheat clip length guide & presets")
        self._btn_clip_tips.clicked.connect(lambda: self._show_clip_suggestions_popup())
        c_row.addWidget(self._btn_clip_tips)

        self._btn_loop_clip = QPushButton("Loop Clip")
        self._btn_loop_clip.setToolTip("Sync A-B Loop to the selected [IN, OUT] clip window")
        self._btn_loop_clip.clicked.connect(self._on_loop_selected_clip)
        c_row.addWidget(self._btn_loop_clip)

        self._btn_save_subclip = QPushButton("Save Subclip")
        self._btn_save_subclip.setToolTip("Save trimmed [IN, OUT] segment into clipguard/clips/ playlist")
        self._btn_save_subclip.clicked.connect(self._on_save_trimmed_subclip)
        c_row.addWidget(self._btn_save_subclip)

        vbox.addLayout(c_row)

        # Custom Timeline Scrubber (with draggable Start/End handles)
        self._timeline = TimelineBar(zone)
        self._timeline.seekRequested.connect(self._player.seek)
        self._timeline.clipRangeChanged.connect(self._on_timeline_clip_range_changed)
        self._timeline.longSelectionWarned.connect(self._on_long_selection_warned)
        vbox.addWidget(self._timeline)

        # Synchronized PyQtGraph Velocity & Distance Panel
        self._telemetry_graph = TelemetryGraphPanel(zone)
        self._telemetry_graph.seekRequested.connect(self._player.seek)
        vbox.addWidget(self._telemetry_graph)

        return zone

    def _vsep(self) -> QFrame:
        line = QFrame(self)
        line.setFrameShape(QFrame.Shape.VLine)
        line.setStyleSheet("color: #1e293b;")
        return line

    # -----------------------------------------------------------------------
    # Keyboard Shortcuts (guarded when typing in text inputs)
    # -----------------------------------------------------------------------

    def _bind_shortcuts(self) -> None:
        def _guarded(fn: Any) -> Any:
            def _wrapped() -> None:
                focused = QApplication.focusWidget()
                if isinstance(focused, QLineEdit):
                    return
                fn()

            return _wrapped

        self._shortcuts: list[QShortcut] = []
        bindings = [
            (Qt.Key.Key_Space, self._player.toggle_play_pause),
            (Qt.Key.Key_Left, lambda: self._player.step_frames(-1)),
            (Qt.Key.Key_Right, lambda: self._player.step_frames(1)),
            (Qt.Key.Key_Comma, lambda: self._player.step_frames(-1)),
            (Qt.Key.Key_Period, lambda: self._player.step_frames(1)),
            (Qt.Key.Key_BracketLeft, self._on_set_loop_a),
            (Qt.Key.Key_BracketRight, self._on_set_loop_b),
            (Qt.Key.Key_Up, lambda: self._jump_relative_flag(-1)),
            (Qt.Key.Key_Down, lambda: self._jump_relative_flag(1)),
        ]
        for key, handler in bindings:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(_guarded(handler))
            self._shortcuts.append(sc)

    # -----------------------------------------------------------------------
    # Drag-and-Drop Video Loading
    # -----------------------------------------------------------------------

    def _is_background_busy(self) -> bool:
        return any(
            w is not None and w.isRunning()
            for w in (self._worker, self._export_worker, self._probe_worker, self._download_worker, self._subclip_worker)
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if self._is_background_busy():
            event.ignore()
            return
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile() and Path(url.toLocalFile()).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS:
                    event.acceptProposedAction()
                    return
                if is_probable_url(url.toString()):
                    event.acceptProposedAction()
                    return
        if mime.hasText() and is_probable_url(mime.text()):
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:
        if self._is_background_busy():
            event.ignore()
            return
        mime = event.mimeData()
        if mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    local = Path(url.toLocalFile())
                    if local.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS and local.exists():
                        self._load_video_file(local)
                        event.acceptProposedAction()
                        return
                elif is_probable_url(url.toString()):
                    self._txt_stream_url.setText(url.toString().strip())
                    self._on_fetch_stream_url()
                    event.acceptProposedAction()
                    return
        if mime.hasText() and is_probable_url(mime.text()):
            self._txt_stream_url.setText(mime.text().strip())
            self._on_fetch_stream_url()
            event.acceptProposedAction()

    # -----------------------------------------------------------------------
    # Video, Model, Preset & Settings Handlers
    # -----------------------------------------------------------------------

    def _on_pick_video(self) -> None:
        start_dir = self.config.last_video_dir or str(Path.home())
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Open Gameplay Video",
            start_dir,
            "Video Files (*.mp4 *.mkv *.avi *.mov *.webm *.m4v);;All Files (*.*)",
        )
        if path_str:
            self._load_video_file(Path(path_str))

    def _load_video_file(self, path: Path) -> None:
        try:
            meta = extract_video_metadata(path)
        except Exception as exc:
            QMessageBox.critical(self, "Failed to Open Video", str(exc))
            return

        self._video_meta = meta
        self.config.last_video_dir = str(path.parent)
        self.config.save()

        self._lbl_video_name.setText(meta.filename)
        self._lbl_video_name.setToolTip(meta.path)
        self._lbl_clip_meta.setText(
            f"{meta.resolution_label}  |  {meta.fps:.1f} FPS  |  {_fmt_time(meta.duration_sec)}"
        )

        self._analysis = None
        self._selected_event = None
        self._player.set_analysis_result(None)
        self._player.load_video(meta)
        self._timeline.set_duration(meta.duration_sec)
        self._timeline.set_events([])
        self._timeline.set_position(0.0)
        self._telemetry_graph.set_duration(meta.duration_sec)
        self._telemetry_graph.clear_telemetry()
        self._telemetry_graph.set_playhead(0.0)
        self._reset_inspector_summary()
        if self._playlist_win is not None:
            self._playlist_win.set_active_video(path)

        # Auto-enable 30s Clip Selection & show Length Suggestions popup when video exceeds 60s
        if meta.duration_sec > LONG_VIDEO_CLIP_PROMPT_SEC:
            default_end = min(meta.duration_sec, 30.0)
            self._set_clip_selection_state(0.0, default_end, enabled=True)
            self._lbl_status.setText(
                f"Long video ({_fmt_time(meta.duration_sec)}) — drag green [ ] handles to choose scan clip."
            )
            if self.isVisible():
                QTimer.singleShot(
                    180,
                    lambda d=meta.duration_sec: self._show_clip_suggestions_popup(
                        f"Long Video ({_fmt_time(d)}) — Selected Initial 30s Clip Window"
                    ),
                )
        else:
            self._set_clip_selection_state(0.0, meta.duration_sec, enabled=False)
            self._lbl_status.setText("Ready to analyze.")
        if hasattr(self, "_mcp_bridge"):
            self._mcp_bridge.sync_full_snapshot()

    # -----------------------------------------------------------------------
    # Stream URL Downloader (yt-dlp) & Clips Playlist Queue
    # -----------------------------------------------------------------------

    def _on_dl_quality_changed(self) -> None:
        val = str(self._cmb_dl_quality.currentData() or "720p60")
        self.config.download_quality = val
        self.config.save()

    def _sync_clips_folder_state(self) -> None:
        """Show/update ``Playlist (N)`` button whenever ``clipguard/clips/`` contains videos."""
        CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        cnt = count_videos_in_folder(CLIPS_DIR)
        self._btn_playlist.setText(f"Playlist ({cnt})")
        self._btn_playlist.setVisible(cnt > 0)
        if self._playlist_win is not None and self._playlist_win.isVisible():
            self._playlist_win.refresh_library()

    def _on_open_playlist_window(self) -> None:
        if self._playlist_win is None:
            self._playlist_win = PlaylistWindow(clips_dir=CLIPS_DIR, parent=self)
            self._playlist_win.clipSelected.connect(self._on_playlist_clip_selected)
            self._playlist_win.deleteClipRequested.connect(self._on_playlist_clip_deleted)
        self._playlist_win.set_active_video(self._video_meta.path if self._video_meta else None)
        self._playlist_win.refresh_library()
        self._playlist_win.show()
        self._playlist_win.raise_()
        self._playlist_win.activateWindow()

    def _on_playlist_clip_selected(self, path: Path, auto_analyze: bool) -> None:
        if self._is_background_busy():
            return
        if not path.exists():
            self._sync_clips_folder_state()
            return
        self._load_video_file(path)
        if auto_analyze:
            self._start_analysis(force_reanalyze=False)

    def _on_playlist_clip_deleted(self, path: Path) -> None:
        target = path.resolve()
        # Release Windows file locks first if the deleted clip is currently loaded in player
        if self._video_meta is not None and Path(self._video_meta.path).resolve() == target:
            self._player.unload_video()
            self._video_meta = None
            self._analysis = None
            self._lbl_video_name.setText("Drop clip (.mp4/.webm/.mkv/.mov)")
            self._lbl_clip_meta.setText("No clip loaded")
            self._timeline.set_duration(0.0)
            self._timeline.set_events([])
            self._telemetry_graph.clear_telemetry()
            self._reset_inspector_summary()

        try:
            cpath = sidecar_cache_path(target)
            cpath.unlink(missing_ok=True)
            target.with_suffix(".clipmeta.json").unlink(missing_ok=True)
            target.unlink(missing_ok=True)
            self._lbl_status.setText(f"Deleted {target.name}")
        except OSError as exc:
            QMessageBox.warning(self, "Could Not Delete File", str(exc))
        self._sync_clips_folder_state()

    def _on_fetch_stream_url(self) -> None:
        url = self._txt_stream_url.text().strip()
        if not is_probable_url(url):
            QMessageBox.information(
                self,
                "Enter Stream URL",
                "Paste a valid https:// YouTube, Twitch, Medal.tv, or Streamable link first.",
            )
            return
        if (
            (self._worker is not None and self._worker.isRunning())
            or (self._probe_worker is not None and self._probe_worker.isRunning())
            or (self._download_worker is not None and self._download_worker.isRunning())
        ):
            return

        self._set_busy_ui(True, "Inspecting stream URL...")
        self._progress.setRange(0, 0)  # Indeterminate pulse during metadata probe
        self._probe_worker = UrlProbeWorker(url)
        self._probe_worker.probeFinished.connect(self._on_url_probe_finished)
        self._probe_worker.probeFailed.connect(self._on_url_probe_failed)
        self._probe_worker.start()

    def _on_url_probe_finished(self, info_obj: object) -> None:
        self._progress.setRange(0, 100)
        if not isinstance(info_obj, RemoteClipInfo):
            self._set_busy_ui(False, "URL probe failed.")
            return

        clip_range: tuple[float, float] | None = None
        low_gameplay = bool(info_obj.storyboard_tiles) and info_obj.gameplay_ratio < 0.22
        if info_obj.duration_sec > LONG_VOD_THRESHOLD_SEC or low_gameplay:
            dlg = VodRangeDialog(info_obj, parent=self)
            if dlg.exec() != VodRangeDialog.DialogCode.Accepted:
                self._set_busy_ui(False, "Download cancelled.")
                return
            clip_range = dlg.selected_range

        quality = str(self._cmb_dl_quality.currentData() or self.config.download_quality or "720p60")
        self._set_busy_ui(True, f"Downloading {info_obj.platform} ({quality})...")
        self._download_worker = UrlDownloadWorker(
            clip_info=info_obj,
            quality=quality,
            clips_dir=CLIPS_DIR,
            clip_range=clip_range,
        )
        self._download_worker.progressChanged.connect(self._on_worker_progress)
        self._download_worker.downloadFinished.connect(self._on_url_download_finished)
        self._download_worker.downloadFailed.connect(self._on_url_download_failed)
        self._download_worker.downloadCancelled.connect(self._on_url_download_cancelled)
        self._download_worker.start()

    def _on_url_probe_failed(self, err: str) -> None:
        self._progress.setRange(0, 100)
        self._set_busy_ui(False, "Could not inspect URL.")
        QMessageBox.warning(self, "Stream URL Error", f"yt-dlp could not read this link:\n\n{err}")

    def _on_url_download_finished(self, local_path_str: str) -> None:
        self._set_busy_ui(False, "Clip downloaded.")
        self._txt_stream_url.clear()
        local_path = Path(local_path_str)
        self._sync_clips_folder_state()
        if local_path.exists():
            self._load_video_file(local_path)
            self._lbl_status.setText(f"Loaded {local_path.name} — click Analyze to scan.")

    def _on_url_download_failed(self, err: str) -> None:
        self._set_busy_ui(False, "Clip download failed.")
        QMessageBox.warning(self, "Clip Download Failed", err)

    def _on_url_download_cancelled(self) -> None:
        self._set_busy_ui(False, "Download cancelled.")
        self._sync_clips_folder_state()

    def _on_pick_model(self) -> None:
        start_dir = str(Path(self.config.model_path).parent) if self.config.model_path else str(Path.home())
        path_str, _ = QFileDialog.getOpenFileName(
            self,
            "Select YOLO Model (.pt or .onnx)",
            start_dir,
            "YOLO Weights (*.pt *.onnx);;All Files (*.*)",
        )
        if not path_str:
            return
        self.config.model_path = path_str
        if not self.config.restore_model_mapping(path_str):
            try:
                cls_names = inspect_model_classes(path_str)
                self.config.class_mapping = auto_map_classes(cls_names)
            except Exception as exc:
                logger.warning("Could not auto-inspect selected model: %s", exc)
        self.config.save()
        self._sync_model_badge()
        self._lbl_status.setText(f"Selected model: {Path(path_str).name}")

    def _sync_model_badge(self) -> None:
        if self.config.model_path:
            p = Path(self.config.model_path)
            self._lbl_model_name.setText(f"Model: {p.name}")
            self._lbl_model_name.setToolTip(str(p))
        else:
            self._lbl_model_name.setText("Model: None (.pt/.onnx)")
            self._lbl_model_name.setToolTip("Click 'Model...' to select YOLOv8 .pt or .onnx weights")

    def _on_preset_changed(self, preset_name: str) -> None:
        if preset_name in PRESETS:
            self.config.apply_preset(preset_name)
            self.config.save()
            self._rescore_cached_telemetry_if_available()

    def _on_open_settings(self) -> None:
        known_cls = self._analysis.available_classes if self._analysis is not None else None
        dlg = SettingsDialog(self.config, known_classes=known_cls, parent=self)
        if dlg.exec() == SettingsDialog.DialogCode.Accepted:
            self._cmb_preset.blockSignals(True)
            self._cmb_preset.setCurrentText(self.config.preset)
            self._cmb_preset.blockSignals(False)
            self._sync_overlay_preferences()
            self._rescore_cached_telemetry_if_available()
            if dlg.yolo_conf_changed and self._video_meta is not None:
                self._lbl_status.setText("Thresholds updated (click Analyze to re-run YOLO at new confidence).")

    def _rescore_cached_telemetry_if_available(self) -> None:
        """Instantly re-run kinematic math & anomaly scoring on cached YOLO detections."""
        if self._analysis is None or not self._analysis.raw_frames:
            return
        rescored = KinematicAnalyzer.analyze(
            raw_frames=self._analysis.raw_frames,
            width=self._analysis.width,
            height=self._analysis.height,
            fps=self._analysis.fps,
            config=self.config,
            video_path=self._analysis.video_path,
            model_path=self._analysis.model_path,
            available_classes=self._analysis.available_classes,
            previous_events=self._analysis.events,
        )
        self._apply_analysis_result(rescored)
        self._lbl_status.setText(f"Re-scored instantly ({self.config.preset}).")

    # -----------------------------------------------------------------------
    # Background Analysis & Synthetic Demo
    # -----------------------------------------------------------------------

    def _start_analysis(self, force_reanalyze: bool = False, show_error_dialog: bool = True) -> None:
        if self._video_meta is None:
            if show_error_dialog:
                QMessageBox.information(
                    self,
                    "No Video Loaded",
                    "Please open or drag-and-drop a video clip first (or click 'Demo' to generate a synthetic clip).",
                )
            return
        if self._worker is not None and self._worker.isRunning():
            return

        clip_range = self._active_clip_range_for_analysis()
        if clip_range is not None:
            msg = f"Analyzing selected clip ({_fmt_time(clip_range[0])} – {_fmt_time(clip_range[1])})..."
        else:
            msg = "Starting analysis..."
        self._set_busy_ui(True, msg)
        prev_events = self._analysis.events if self._analysis is not None else None
        self._worker = AnalysisWorker(
            video_meta=self._video_meta,
            config=self.config,
            previous_events=prev_events,
            force_reanalyze=force_reanalyze,
            clip_range_sec=clip_range,
        )
        self._worker.progressChanged.connect(self._on_worker_progress)
        self._worker.analysisFinished.connect(self._on_analysis_finished)
        if show_error_dialog:
            self._worker.analysisFailed.connect(self._on_analysis_failed)
        else:
            self._worker.analysisFailed.connect(lambda _err: self._set_busy_ui(False, "Analysis failed."))
        self._worker.analysisCancelled.connect(self._on_analysis_cancelled)
        self._worker.start()

    def _on_load_synthetic_demo(self) -> None:
        """Generate a playable synthetic 60 FPS range clip + full multi-tier anomaly telemetry."""
        if self._worker is not None and self._worker.isRunning():
            return
        try:
            self._set_busy_ui(True, "Generating synthetic 60 FPS demo clip...")
            QApplication.processEvents()
            demo_path = Path.home() / ".clipguard" / "demo" / "clipguard_synthetic_demo.mp4"
            meta, result = build_synthetic_demo_session(
                output_video_path=demo_path,
                config=self.config,
                progress_cb=lambda cur, tot: self._on_worker_progress(cur, tot, "Rendering synthetic range..."),
            )
            self._set_busy_ui(False, "Demo clip ready.")
            self._video_meta = meta
            self._lbl_video_name.setText(meta.filename)
            self._lbl_clip_meta.setText(
                f"{meta.resolution_label}  |  {meta.fps:.1f} FPS  |  {_fmt_time(meta.duration_sec)}"
            )
            self._player.load_video(meta)
            self._timeline.set_duration(meta.duration_sec)
            self._set_clip_selection_state(0.0, meta.duration_sec, enabled=False)
            self._telemetry_graph.set_duration(meta.duration_sec)
            self._apply_analysis_result(result)
        except Exception as exc:
            self._set_busy_ui(False, "Demo generation failed.")
            QMessageBox.critical(self, "Synthetic Demo Error", str(exc))

    def _on_cancel_background_job(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._lbl_status.setText("Cancelling...")
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.request_cancel()
            self._lbl_status.setText("Cancelling export...")
        if self._download_worker is not None and self._download_worker.isRunning():
            self._download_worker.request_cancel()
            self._lbl_status.setText("Cancelling download...")

    def _set_busy_ui(self, busy: bool, message: str) -> None:
        self._progress.setVisible(busy)
        if busy:
            self._progress.setValue(0)
        self._btn_cancel.setVisible(busy)
        self._btn_analyze.setEnabled(not busy)
        self._btn_demo.setEnabled(not busy)
        self._btn_open_video.setEnabled(not busy)
        self._btn_fetch_url.setEnabled(not busy)
        self._txt_stream_url.setEnabled(not busy)
        self._lbl_status.setText(message)
        if hasattr(self, "_mcp_bridge"):
            self._mcp_bridge.sync_full_snapshot(
                job_status="working" if busy else "idle",
                job_progress_pct=0 if busy else 100,
                job_message=message,
            )

    def _on_worker_progress(self, cur: int, total: int, msg: str) -> None:
        pct = int(round((cur / max(1, total)) * 100.0))
        self._progress.setValue(max(0, min(100, pct)))
        self._lbl_status.setText(msg)
        if hasattr(self, "_mcp_bridge"):
            self._mcp_bridge.update_job_progress("working", max(0, min(100, pct)), msg)

    def _on_analysis_finished(self, result_obj: object) -> None:
        self._set_busy_ui(False, "Analysis complete.")
        if not isinstance(result_obj, AnalysisResult):
            return
        if self._video_meta is None:
            return
        if result_obj.video_path and Path(result_obj.video_path).resolve() != Path(self._video_meta.path).resolve():
            return
        if result_obj.available_classes and not (
            self.config.class_mapping.head or self.config.class_mapping.body or self.config.class_mapping.enemy
        ):
            self.config.class_mapping = auto_map_classes(result_obj.available_classes)
            self.config.save()
        self._apply_analysis_result(result_obj)

    def _on_analysis_failed(self, err: str) -> None:
        self._set_busy_ui(False, "Analysis failed.")
        QMessageBox.warning(self, "Analysis Error", err)

    def _on_analysis_cancelled(self) -> None:
        self._set_busy_ui(False, "Analysis cancelled.")

    def _apply_analysis_result(self, result: AnalysisResult) -> None:
        self._analysis = result
        self._player.set_analysis_result(result)
        self._timeline.set_events(result.events)
        full_dur = self._video_meta.duration_sec if self._video_meta is not None else result.duration_sec
        self._telemetry_graph.set_analysis_result(result, full_duration_sec=full_dur)
        self._refresh_summary_card()
        self._populate_event_list()
        if self._playlist_win is not None and self._playlist_win.isVisible():
            self._playlist_win.refresh_library()
        if hasattr(self, "_mcp_bridge"):
            self._mcp_bridge.sync_full_snapshot(job_status="idle")

    # -----------------------------------------------------------------------
    # Clip Selection / Timeline Trim Handlers & Suggestions Popup
    # -----------------------------------------------------------------------

    def _active_clip_range_for_analysis(self) -> tuple[float, float] | None:
        if self._video_meta is None or not self._timeline.clip_selection_enabled:
            return None
        s, e = self._timeline.clip_range
        if s <= 0.05 and e >= self._video_meta.duration_sec - 0.05:
            return None
        return (s, e)

    def _set_clip_selection_state(self, start_sec: float, end_sec: float, enabled: bool) -> None:
        self._btn_clip_trim.blockSignals(True)
        self._btn_clip_trim.setChecked(enabled)
        self._btn_clip_trim.blockSignals(False)
        self._timeline.set_clip_selection(start_sec, end_sec, enabled=enabled)
        s, e = self._timeline.clip_range
        self._telemetry_graph.set_clip_selection(s, e, enabled=enabled)
        self._refresh_clip_range_labels()

    def _on_clip_trim_toggled(self, enabled: bool) -> None:
        if self._video_meta is None:
            self._btn_clip_trim.blockSignals(True)
            self._btn_clip_trim.setChecked(False)
            self._btn_clip_trim.blockSignals(False)
            return
        dur = self._video_meta.duration_sec
        s, e = self._timeline.clip_range
        if enabled and (e <= s + 0.5 or (s <= 0.01 and e >= dur - 0.01 and dur > 35.0)):
            # Center a 30s window around current playhead
            cur = self._player.current_time
            half = min(15.0, dur * 0.45)
            s = max(0.0, min(dur - 2 * half, cur - half))
            e = min(dur, s + min(30.0, dur))
        self._set_clip_selection_state(s, e, enabled=enabled)

    def _on_timeline_clip_range_changed(self, start_sec: float, end_sec: float) -> None:
        self._telemetry_graph.set_clip_selection(start_sec, end_sec, enabled=self._timeline.clip_selection_enabled)
        self._refresh_clip_range_labels()
        if hasattr(self, "_mcp_bridge"):
            self._mcp_bridge.sync_full_snapshot()

    def _on_set_clip_in_at_playhead(self) -> None:
        if self._video_meta is None:
            return
        cur = self._player.current_time
        _, e = self._timeline.clip_range
        if not self._timeline.clip_selection_enabled or e <= cur + 2.0:
            e = min(self._video_meta.duration_sec, cur + 30.0)
        self._set_clip_selection_state(cur, max(cur + 2.0, e), enabled=True)

    def _on_set_clip_out_at_playhead(self) -> None:
        if self._video_meta is None:
            return
        cur = self._player.current_time
        s, _ = self._timeline.clip_range
        if not self._timeline.clip_selection_enabled or cur <= s + 2.0:
            s = max(0.0, cur - 30.0)
        self._set_clip_selection_state(min(s, max(0.0, cur - 2.0)), cur, enabled=True)

    def _apply_clip_length_preset(self, length_sec: float) -> None:
        if self._video_meta is None:
            return
        dur = self._video_meta.duration_sec
        if length_sec <= 0.0 or length_sec >= dur:
            self._set_clip_selection_state(0.0, dur, enabled=False)
            return
        cur = self._player.current_time
        s_cur, _ = self._timeline.clip_range
        # Anchor from current playhead if inside video, else current clip_start
        anchor = cur if 0.0 < cur < dur - 1.0 else s_cur
        s = max(0.0, min(dur - length_sec, anchor))
        e = min(dur, s + length_sec)
        self._set_clip_selection_state(s, e, enabled=True)
        self._player.seek(s)

    def _refresh_clip_range_labels(self) -> None:
        if self._video_meta is None or not self._timeline.clip_selection_enabled:
            self._lbl_clip_range.setText("Full Video")
            self._lbl_clip_range.setStyleSheet("font-family: Consolas; font-size: 11px; color: #94a3b8;")
            self._lbl_clip_hint.setText("")
            self._btn_analyze.setText("Analyze")
            return

        s, e = self._timeline.clip_range
        span = max(0.0, e - s)
        warn = span > 90.0
        col = "#fbbf24" if warn else "#34d399"
        self._lbl_clip_range.setText(f"IN {_fmt_time(s)} → OUT {_fmt_time(e)}  ({span:.1f}s)")
        self._lbl_clip_range.setStyleSheet(f"font-family: Consolas; font-size: 11px; color: {col}; font-weight: 700;")
        self._lbl_clip_hint.setText(f"•  {clip_length_guidance_hint(span)}")
        self._btn_analyze.setText(f"Analyze Clip ({span:.0f}s)")

    def _show_clip_suggestions_popup(self, header_text: str | None = None) -> None:
        if self._clip_tips_popup is None:
            self._clip_tips_popup = ClipSuggestionsPopup(self)
            self._clip_tips_popup.presetLengthRequested.connect(self._apply_clip_length_preset)
        self._clip_tips_popup.show_above_widget(self._btn_clip_tips, header_text=header_text)

    def _on_long_selection_warned(self, span_sec: float) -> None:
        if self.isVisible():
            self._show_clip_suggestions_popup(
                f"Selected Clip Is {span_sec:.0f}s — Shorter 15s–60s Windows Scan Faster & Sharper"
            )

    def _on_loop_selected_clip(self) -> None:
        if self._video_meta is None:
            return
        if not self._timeline.clip_selection_enabled:
            self._on_clip_trim_toggled(True)
        s, e = self._timeline.clip_range
        self._player.set_loop_point_a(s)
        self._player.set_loop_point_b(e)
        self._btn_ab_loop.setChecked(True)
        self._timeline.set_ab_loop(self._player.loop_a, self._player.loop_b, self._player.ab_loop_enabled)
        self._player.seek(s)

    def _on_save_trimmed_subclip(self) -> None:
        if self._video_meta is None:
            QMessageBox.information(self, "No Video Loaded", "Load a video first before saving a trimmed subclip.")
            return
        if self._subclip_worker is not None and self._subclip_worker.isRunning():
            return
        if not self._timeline.clip_selection_enabled:
            QMessageBox.information(
                self, "Enable Clip Trim", "Enable 'Clip Trim' and slide the green [ ] handles to select a subclip first."
            )
            return

        s, e = self._timeline.clip_range
        src = Path(self._video_meta.path)
        CLIPS_DIR.mkdir(parents=True, exist_ok=True)
        out_name = f"{src.stem}_clip_{int(round(s))}s-{int(round(e))}s.mp4"
        out_path = CLIPS_DIR / out_name

        self._set_busy_ui(True, f"Saving {e - s:.1f}s subclip to clips/...")
        self._progress.setRange(0, 0)
        self._subclip_worker = SubclipSaveWorker(src, s, e, out_path)
        self._subclip_worker.saveFinished.connect(self._on_subclip_saved)
        self._subclip_worker.saveFailed.connect(self._on_subclip_failed)
        self._subclip_worker.start()

    def _on_subclip_saved(self, saved_path: str) -> None:
        self._progress.setRange(0, 100)
        self._set_busy_ui(False, f"Saved subclip: {Path(saved_path).name}")
        self._sync_clips_folder_state()

    def _on_subclip_failed(self, err: str) -> None:
        self._progress.setRange(0, 100)
        self._set_busy_ui(False, "Failed to save subclip.")
        QMessageBox.warning(self, "Subclip Save Error", err)

    # -----------------------------------------------------------------------
    # Inspector Summary, Filtering & Reviewer Actions
    # -----------------------------------------------------------------------

    def _reset_inspector_summary(self) -> None:
        self._lbl_risk_score.setText("-- / 100")
        self._lbl_risk_score.setStyleSheet("color: #e2e8f0;")
        self._lbl_risk_tier.setText("UNANALYZED")
        self._lbl_risk_tier.setStyleSheet("color: #64748b; font-weight: 700; font-size: 11px;")
        self._lbl_cnt_red.setText("RED: 0")
        self._lbl_cnt_ora.setText("ORANGE: 0")
        self._lbl_cnt_yel.setText("YELLOW: 0")
        self._lbl_behavior_profile.setText("Legitbot / Flick Profile: Run Analyze to measure graze & bone stats")
        self._event_list.clear()
        self._visible_events.clear()
        self._set_reviewer_controls_enabled(False)

    def _refresh_summary_card(self) -> None:
        if self._analysis is None:
            self._reset_inspector_summary()
            return
        score = self._analysis.recompute_risk_score()
        counts = self._analysis.counts_by_severity(include_false_positives=False)
        combat_frames = sum(1 for f in self._analysis.frames if f.active_target is not None)

        if combat_frames < 8 and score == 0:
            self._lbl_risk_score.setText("-- / 100")
            self._lbl_risk_score.setStyleSheet("color: #94a3b8;")
            self._lbl_risk_tier.setText("NO TARGETS / NON-GAMEPLAY")
            self._lbl_risk_tier.setStyleSheet("color: #fbbf24; font-weight: 700; font-size: 11px;")
        else:
            if score >= 70:
                col, tier = "#ff3b5c", "HIGH / CRITICAL"
            elif score >= 40:
                col, tier = "#ff9f1c", "MODERATE SUSPICION"
            elif score >= 15:
                col, tier = "#ffd166", "LOW / REVIEW CONTEXT"
            else:
                col, tier = "#4ade80", "CLEAN"

            self._lbl_risk_score.setText(f"{score} / 100")
            self._lbl_risk_score.setStyleSheet(f"color: {col};")
            self._lbl_risk_tier.setText(tier)
            self._lbl_risk_tier.setStyleSheet(f"color: {col}; font-weight: 700; font-size: 11px;")

        self._lbl_cnt_red.setText(f"RED: {counts[SEVERITY_RED]}")
        self._lbl_cnt_ora.setText(f"ORANGE: {counts[SEVERITY_ORANGE]}")
        self._lbl_cnt_yel.setText(f"YELLOW: {counts[SEVERITY_YELLOW]}")

        bp = self._analysis.behavior_profile
        dev_badge = "CUDA" if "CUDA" in self._analysis.compute_device else self._analysis.compute_device
        graze_line = (
            f"Graze avg: {bp.graze_mean_px:.1f}+/-{bp.graze_std_px:.1f}px "
            f"(relock {bp.relock_count}/{bp.graze_count}, shots {bp.relock_shot_count})"
            if bp.graze_count > 0
            else f"Fast flicks: {bp.fast_flick_count} (0 grazes)"
        )
        lag_txt = f"{bp.median_strafe_lag_ms:.0f}ms" if bp.median_strafe_lag_ms is not None else "--"
        sw_txt = f"{bp.min_target_switch_ms:.0f}ms" if bp.min_target_switch_ms is not None else "--"
        self._lbl_behavior_profile.setText(
            f"[{dev_badge}] Closet Index: {bp.closet_suspicion_score}/100  |  Bone Hops: {bp.bone_switch_count}\n"
            f"{graze_line}\n"
            f"Off-Center Bones: {bp.off_center_bone_pct:.0f}%  |  Strafe Lag: {lag_txt}  |  Switch: {sw_txt}"
        )

        if self._video_meta is not None:
            eff = self._analysis.effective_fps
            fps_txt = (
                f"{self._video_meta.fps:.1f} FPS ({eff:.0f} eff)"
                if self._analysis.duplicate_frames > max(3, int(0.05 * len(self._analysis.raw_frames)))
                else f"{self._video_meta.fps:.1f} FPS"
            )
            self._lbl_clip_meta.setText(
                f"{self._video_meta.resolution_label}  |  {fps_txt}  |  {_fmt_time(self._video_meta.duration_sec)}"
            )

    def _set_event_filter(self, filter_key: str) -> None:
        self._active_filter = filter_key
        self._populate_event_list()

    def _populate_event_list(self) -> None:
        prev_id = self._selected_event.event_id if self._selected_event else None
        self._event_list.clear()
        self._visible_events.clear()
        if self._analysis is None:
            self._set_reviewer_controls_enabled(False)
            return

        icons = {
            SEVERITY_RED: _dot_icon("#ff3b5c"),
            SEVERITY_ORANGE: _dot_icon("#ff9f1c"),
            SEVERITY_YELLOW: _dot_icon("#ffd166"),
        }

        restore_row = -1
        for ev in self._analysis.events:
            if self._active_filter != "ALL" and ev.severity != self._active_filter:
                continue
            row_idx = len(self._visible_events)
            self._visible_events.append(ev)

            status_suffix = ""
            if ev.status == "confirmed":
                status_suffix = "  [CONFIRMED]"
            elif ev.status == "false_positive":
                status_suffix = "  [FALSE POS]"

            txt = f"{_fmt_time(ev.timestamp)}   {ev.label}{status_suffix}\n   {ev.key_metric}"
            if ev.note:
                txt += f"  |  \"{ev.note}\""

            item = QListWidgetItem(icons.get(ev.severity, QIcon()), txt)
            if ev.status == "false_positive":
                item.setForeground(QColor("#64748b"))
            elif ev.status == "confirmed":
                item.setForeground(QColor("#f8fafc"))
            self._event_list.addItem(item)
            if prev_id and ev.event_id == prev_id:
                restore_row = row_idx

        if restore_row >= 0:
            self._event_list.setCurrentRow(restore_row)
        else:
            self._selected_event = None
            self._set_reviewer_controls_enabled(False)

    def _on_event_item_clicked(self, item: QListWidgetItem) -> None:
        row = self._event_list.row(item)
        if 0 <= row < len(self._visible_events):
            ev = self._visible_events[row]
            self._focus_and_seek_event(ev)

    def _on_current_event_changed(self, current: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if current is None:
            self._selected_event = None
            self._set_reviewer_controls_enabled(False)
            return
        row = self._event_list.row(current)
        if 0 <= row < len(self._visible_events):
            ev = self._visible_events[row]
            self._selected_event = ev
            self._set_reviewer_controls_enabled(True)
            self._lbl_selected_event.setText(f"[{ev.severity}] {ev.label} @ {_fmt_time(ev.timestamp)} — {ev.key_metric}")
            self._btn_confirm.setChecked(ev.status == "confirmed")
            self._btn_fp.setChecked(ev.status == "false_positive")
            self._txt_note.setText(ev.note)

    def _focus_and_seek_event(self, ev: FlaggedEvent) -> None:
        """Seek to ``event_time - 1.5s`` and set playback speed to ``0.25x`` automatically."""
        self._selected_event = ev
        self._set_playback_speed(0.25)
        pre_roll = max(0.0, ev.timestamp - 1.5)
        self._player.seek(pre_roll)

    def _jump_relative_flag(self, direction: int) -> None:
        """Jump to previous (``-1``) or next (``+1``) visible flagged event."""
        if not self._visible_events:
            return
        cur_row = self._event_list.currentRow()
        if cur_row < 0:
            cur_t = self._player.current_time
            if direction > 0:
                next_idx = next(
                    (i for i, e in enumerate(self._visible_events) if e.timestamp > cur_t + 0.05),
                    0,
                )
            else:
                prev_candidates = [i for i, e in enumerate(self._visible_events) if e.timestamp < cur_t - 0.05]
                next_idx = prev_candidates[-1] if prev_candidates else len(self._visible_events) - 1
        else:
            next_idx = (cur_row + direction) % len(self._visible_events)

        self._event_list.setCurrentRow(next_idx)
        self._focus_and_seek_event(self._visible_events[next_idx])

    def _set_reviewer_controls_enabled(self, enabled: bool) -> None:
        self._btn_confirm.setEnabled(enabled)
        self._btn_fp.setEnabled(enabled)
        self._txt_note.setEnabled(enabled)
        if not enabled:
            self._btn_confirm.setChecked(False)
            self._btn_fp.setChecked(False)
            self._txt_note.clear()
            self._lbl_selected_event.setText("Select a flagged event to review (seeks -1.5s @ 0.25x)")

    def _on_confirm_event(self, checked: bool) -> None:
        if self._selected_event is None:
            return
        self._selected_event.status = "confirmed" if checked else "unreviewed"
        self._btn_fp.setChecked(False)
        self._after_review_mutation()

    def _on_mark_false_positive(self, checked: bool) -> None:
        if self._selected_event is None:
            return
        self._selected_event.status = "false_positive" if checked else "unreviewed"
        self._btn_confirm.setChecked(False)
        self._after_review_mutation()

    def _on_note_edited(self, text: str) -> None:
        if self._selected_event is None:
            return
        self._selected_event.note = text.strip()
        if self._analysis is not None and self.config.save_sidecar_cache:
            save_inference_cache(self._analysis)

    def _after_review_mutation(self) -> None:
        if self._analysis is None:
            return
        self._refresh_summary_card()
        self._timeline.set_events(self._analysis.events)
        self._telemetry_graph.refresh_event_markers(self._analysis.events)
        self._player.set_analysis_result(self._analysis)
        if self.config.save_sidecar_cache:
            save_inference_cache(self._analysis)
        self._populate_event_list()
        if hasattr(self, "_mcp_bridge"):
            self._mcp_bridge.sync_full_snapshot()

    # -----------------------------------------------------------------------
    # Overlays, Transport & Sync Callbacks
    # -----------------------------------------------------------------------

    def _on_overlay_toggled(self) -> None:
        self.config.show_boxes = self._chk_boxes.isChecked()
        self.config.show_skeleton = self._chk_skeleton.isChecked()
        self.config.show_trail = self._chk_trail.isChecked()
        self.config.show_vector = self._chk_vector.isChecked()
        self.config.show_hud = self._chk_hud.isChecked()
        self.config.save()
        self._sync_overlay_preferences()

    def _on_zoom_selected(self, zoom: float) -> None:
        self.config.zoom_factor = zoom
        self.config.save()
        self._sync_overlay_preferences()

    def _sync_overlay_preferences(self) -> None:
        self._player.set_overlay_options(
            show_boxes=self.config.show_boxes,
            show_trail=self.config.show_trail,
            show_vector=self.config.show_vector,
            show_hud=self.config.show_hud,
            zoom_factor=self.config.zoom_factor,
            crosshair_offset=(self.config.crosshair_offset_x, self.config.crosshair_offset_y),
            show_skeleton=self.config.show_skeleton,
        )

    def _set_playback_speed(self, speed: float) -> None:
        self._player.set_speed(speed)
        btn = self._speed_buttons.get(speed)
        if btn is not None:
            btn.setChecked(True)

    def _on_set_loop_a(self) -> None:
        self._player.set_loop_point_a()
        self._timeline.set_ab_loop(self._player.loop_a, self._player.loop_b, self._player.ab_loop_enabled)

    def _on_set_loop_b(self) -> None:
        self._player.set_loop_point_b()
        self._btn_ab_loop.setChecked(self._player.ab_loop_enabled)
        self._timeline.set_ab_loop(self._player.loop_a, self._player.loop_b, self._player.ab_loop_enabled)

    def _on_toggle_ab_loop(self, enabled: bool) -> None:
        active = self._player.toggle_ab_loop(enabled)
        self._btn_ab_loop.blockSignals(True)
        self._btn_ab_loop.setChecked(active)
        self._btn_ab_loop.blockSignals(False)
        self._timeline.set_ab_loop(self._player.loop_a, self._player.loop_b, active)

    def _on_mute_toggled(self, muted: bool) -> None:
        self._btn_mute.setText("Mute" if muted else "Vol")
        self._player.set_muted(muted)

    def _on_player_position_changed(self, t_sec: float) -> None:
        self._timeline.set_position(t_sec)
        self._telemetry_graph.set_playhead(t_sec)
        dur = self._video_meta.duration_sec if self._video_meta else 0.0
        fps = self._video_meta.fps if self._video_meta else 60.0
        frame_num = int(round(t_sec * fps))
        self._lbl_timestamp.setText(f"{_fmt_time(t_sec)} / {_fmt_time(dur)}  [F {frame_num}]")
        if hasattr(self, "_mcp_bridge"):
            self._mcp_bridge.update_playhead_fast(t_sec)

    def _on_player_state_changed(self, playing: bool) -> None:
        self._btn_play.setText("Pause" if playing else "Play")
        if hasattr(self, "_mcp_bridge"):
            self._mcp_bridge.update_playhead_fast(self._player.current_time, is_playing=playing)

    # -----------------------------------------------------------------------
    # Embedded MCP Server Pill Handlers
    # -----------------------------------------------------------------------

    def _refresh_mcp_pill(self) -> None:
        running = hasattr(self, "_mcp_runner") and self._mcp_runner.is_running
        port = self._mcp_runner.port if hasattr(self, "_mcp_runner") else self.config.mcp_port
        url = self._mcp_runner.endpoint_url if hasattr(self, "_mcp_runner") else f"http://127.0.0.1:{port}/mcp"

        if running:
            self._btn_mcp_pill.setIcon(_dot_icon("#22c55e", 9))
            self._btn_mcp_pill.setText(f"MCP: ON ({port}) ")
            self._btn_mcp_pill.setStyleSheet(
                "QToolButton { background-color: #0d281e; color: #4ade80; border: 1px solid #10b981; "
                "border-radius: 5px; padding: 4px 8px; font-size: 11px; font-weight: 700; }"
            )
            self._btn_mcp_pill.setToolTip(f"MCP Streamable HTTP active at {url}\nClick to copy URL or stop server.")
            self._act_mcp_toggle.setText("Stop MCP Server")
        elif hasattr(self, "_mcp_runner") and self._mcp_runner.last_error:
            self._btn_mcp_pill.setIcon(_dot_icon("#f59e0b", 9))
            self._btn_mcp_pill.setText(f"MCP: BUSY ({port}) ")
            self._btn_mcp_pill.setStyleSheet(
                "QToolButton { background-color: #3b2610; color: #fbbf24; border: 1px solid #d97706; "
                "border-radius: 5px; padding: 4px 8px; font-size: 11px; font-weight: 700; }"
            )
            self._btn_mcp_pill.setToolTip(f"MCP server inactive: {self._mcp_runner.last_error}")
            self._act_mcp_toggle.setText(f"Retry Start MCP Server ({port})")
        else:
            self._btn_mcp_pill.setIcon(_dot_icon("#64748b", 9))
            self._btn_mcp_pill.setText(f"MCP: OFF ({port}) ")
            self._btn_mcp_pill.setStyleSheet(
                "QToolButton { background-color: #162032; color: #94a3b8; border: 1px solid #334155; "
                "border-radius: 5px; padding: 4px 8px; font-size: 11px; font-weight: 600; }"
            )
            self._btn_mcp_pill.setToolTip(f"MCP server stopped ({url})\nClick to start server or copy URL.")
            self._act_mcp_toggle.setText(f"Start MCP Server ({port})")

    def _on_copy_mcp_url(self) -> None:
        url = self._mcp_runner.endpoint_url
        QApplication.clipboard().setText(url)
        self._lbl_status.setText(f"Copied MCP URL: {url}")

    def _on_copy_mcp_json(self) -> None:
        snippet = (
            '{\n  "mcpServers": {\n    "clipguard": {\n'
            f'      "type": "http",\n      "url": "{self._mcp_runner.endpoint_url}"\n'
            "    }\n  }\n}"
        )
        QApplication.clipboard().setText(snippet)
        self._lbl_status.setText("Copied .mcp.json snippet to clipboard.")

    def _on_toggle_mcp_server(self) -> None:
        if self._mcp_runner.is_running:
            self._mcp_runner.stop()
            self.config.mcp_enabled = False
            self.config.save()
            self._lbl_status.setText("MCP server stopped.")
        else:
            ok = self._mcp_runner.start(port=self.config.mcp_port)
            self.config.mcp_enabled = bool(ok)
            self.config.save()
            if ok:
                self._lbl_status.setText(f"MCP server listening at {self._mcp_runner.endpoint_url}")
            else:
                QMessageBox.warning(self, "MCP Server Could Not Start", self._mcp_runner.last_error)
        self._refresh_mcp_pill()

    # -----------------------------------------------------------------------
    # Export Handlers
    # -----------------------------------------------------------------------

    def _on_export_json(self) -> None:
        if self._analysis is None:
            QMessageBox.information(self, "Nothing to Export", "Run Analyze on a clip before exporting a report.")
            return
        default_name = f"{Path(self._analysis.video_path).stem}_clipguard_report.json"
        out_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export JSON Forensic Report",
            str(Path(self.config.last_video_dir or Path.home()) / default_name),
            "JSON Files (*.json)",
        )
        if not out_str:
            return
        try:
            saved = export_json_report(self._analysis, self.config, out_str, include_frame_telemetry=False)
            self._lbl_status.setText(f"Saved JSON report: {saved.name}")
        except Exception as exc:
            QMessageBox.critical(self, "JSON Export Failed", str(exc))

    def _on_export_mp4(self, highlights_only: bool = True) -> None:
        if self._analysis is None:
            QMessageBox.information(self, "Nothing to Export", "Run Analyze on a clip before exporting an MP4.")
            return
        if self._export_worker is not None and self._export_worker.isRunning():
            return

        suffix = "highlights" if highlights_only else "annotated_full"
        default_name = f"{Path(self._analysis.video_path).stem}_{suffix}.mp4"
        out_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export Annotated MP4 Clip",
            str(Path(self.config.last_video_dir or Path.home()) / default_name),
            "MP4 Video (*.mp4)",
        )
        if not out_str:
            return

        self._set_busy_ui(True, "Rendering annotated MP4...")
        self._export_worker = ExportVideoWorker(
            result=self._analysis,
            config=self.config,
            output_path=out_str,
            highlights_only=highlights_only,
        )
        self._export_worker.progressChanged.connect(self._on_worker_progress)
        self._export_worker.exportFinished.connect(self._on_export_finished)
        self._export_worker.exportFailed.connect(self._on_export_failed)
        self._export_worker.exportCancelled.connect(self._on_export_cancelled)
        self._export_worker.start()

    def _on_export_finished(self, out_path: str) -> None:
        self._set_busy_ui(False, f"Exported MP4: {Path(out_path).name}")
        QMessageBox.information(self, "MP4 Export Complete", f"Annotated clip saved to:\n{out_path}")

    def _on_export_failed(self, err: str) -> None:
        self._set_busy_ui(False, "MP4 export failed.")
        QMessageBox.warning(self, "MP4 Export Error", err)

    def _on_export_cancelled(self) -> None:
        self._set_busy_ui(False, "MP4 export cancelled.")

    # -----------------------------------------------------------------------
    # Shutdown Cleanup
    # -----------------------------------------------------------------------

    def closeEvent(self, event: QCloseEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self._worker.wait(2000)
        if self._export_worker is not None and self._export_worker.isRunning():
            self._export_worker.request_cancel()
            self._export_worker.wait(2000)
        if self._download_worker is not None and self._download_worker.isRunning():
            self._download_worker.request_cancel()
            self._download_worker.wait(2000)
        if self._probe_worker is not None and self._probe_worker.isRunning():
            self._probe_worker.wait(1500)
        if self._subclip_worker is not None and self._subclip_worker.isRunning():
            self._subclip_worker.wait(2000)
        if self._clip_tips_popup is not None:
            self._clip_tips_popup.close()
        if self._playlist_win is not None:
            self._playlist_win.close()
        if hasattr(self, "_mcp_runner"):
            self._mcp_runner.stop()
        cleanup_captured_frames()
        self._player.shutdown()
        self.config.save()
        super().closeEvent(event)
