"""Settings dialog for heuristic thresholds, YOLO class mapping, and crosshair calibration."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.config import PRESETS, AppConfig, ClassMapping
from app.core.detector import auto_map_classes, inspect_model_classes

logger = logging.getLogger(__name__)


class SettingsDialog(QDialog):
    """Modal configuration dialog for fine-tuning ClipGuard heuristics and class roles."""

    def __init__(
        self,
        config: AppConfig,
        known_classes: dict[int, str] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("ClipGuard — Detection & Calibration Settings")
        self.setMinimumSize(620, 650)
        self._config = config
        self._classes: dict[int, str] = dict(known_classes or {})
        self._role_combos: dict[int, QComboBox] = {}
        self.yolo_conf_changed: bool = False

        self._build_ui()
        self._load_from_config()
        self._populate_model_classes(silent=True)

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setSpacing(12)

        # ------------------------------------------------------------------
        # 1. Kinematic & YOLO Threshold Sliders
        # ------------------------------------------------------------------
        grp_thresh = QGroupBox("Heuristic & Inference Thresholds")
        form = QFormLayout(grp_thresh)
        form.setSpacing(8)

        self._sld_snap_vel, self._lbl_snap_vel = self._make_slider_row(500, 6000, 50, " px/s")
        form.addRow("Min Snap Velocity:", self._wrap_slider(self._sld_snap_vel, self._lbl_snap_vel))

        self._sld_snap_dist, self._lbl_snap_dist = self._make_slider_row(20, 250, 5, " px")
        form.addRow("Min Snap Gap Distance:", self._wrap_slider(self._sld_snap_dist, self._lbl_snap_dist))

        self._sld_lock_rad, self._lbl_lock_rad = self._make_slider_row(20, 350, 5, " px", scale=0.1, fmt="{:.1f}")
        form.addRow("Pixel-Lock Radius:", self._wrap_slider(self._sld_lock_rad, self._lbl_lock_rad))

        self._sld_lock_fr, self._lbl_lock_fr = self._make_slider_row(4, 60, 1, " frames")
        form.addRow("Min Lock Duration:", self._wrap_slider(self._sld_lock_fr, self._lbl_lock_fr))

        self._sld_lin, self._lbl_lin = self._make_slider_row(850, 999, 1, "", scale=0.001, fmt="{:.3f}")
        form.addRow("Path Linearity Threshold:", self._wrap_slider(self._sld_lin, self._lbl_lin))

        self._sld_graze, self._lbl_graze = self._make_slider_row(15, 80, 1, " px")
        form.addRow("Magnet Graze FOV Band:", self._wrap_slider(self._sld_graze, self._lbl_graze))

        self._sld_soft_lag, self._lbl_soft_lag = self._make_slider_row(20, 140, 5, " ms")
        form.addRow("Soft-Lock Strafe Lag Max:", self._wrap_slider(self._sld_soft_lag, self._lbl_soft_lag))

        self._sld_esp_sw, self._lbl_esp_sw = self._make_slider_row(40, 220, 5, " ms")
        form.addRow("ESP Auto-Switch Max:", self._wrap_slider(self._sld_esp_sw, self._lbl_esp_sw))

        self._sld_conf, self._lbl_conf = self._make_slider_row(10, 90, 1, "", scale=0.01, fmt="{:.2f}")
        form.addRow("YOLO Confidence Floor:", self._wrap_slider(self._sld_conf, self._lbl_conf))

        preset_row = QHBoxLayout()
        preset_row.addWidget(QLabel("Reset sliders from preset:"))
        for name in PRESETS:
            btn = QPushButton(name)
            btn.clicked.connect(lambda _checked=False, n=name: self._apply_preset_preview(n))
            preset_row.addWidget(btn)
        preset_row.addStretch(1)
        form.addRow("", preset_row)
        root.addWidget(grp_thresh)

        # ------------------------------------------------------------------
        # 2. Crosshair X/Y Offset Calibration
        # ------------------------------------------------------------------
        grp_ch = QGroupBox("Crosshair Center Offset Calibration (Pixels from Screen Center)")
        ch_layout = QHBoxLayout(grp_ch)

        ch_layout.addWidget(QLabel("Offset X:"))
        self._spn_ox = QSpinBox()
        self._spn_ox.setRange(-400, 400)
        self._spn_ox.setSuffix(" px")
        ch_layout.addWidget(self._spn_ox)

        ch_layout.addSpacing(12)
        ch_layout.addWidget(QLabel("Offset Y:"))
        self._spn_oy = QSpinBox()
        self._spn_oy.setRange(-400, 400)
        self._spn_oy.setSuffix(" px")
        ch_layout.addWidget(self._spn_oy)

        btn_reset_ch = QPushButton("Reset (0, 0)")
        btn_reset_ch.clicked.connect(lambda: (self._spn_ox.setValue(0), self._spn_oy.setValue(0)))
        ch_layout.addWidget(btn_reset_ch)
        ch_layout.addStretch(1)
        root.addWidget(grp_ch)

        # ------------------------------------------------------------------
        # 3. YOLO Model Class Mapping (model.names)
        # ------------------------------------------------------------------
        grp_cls = QGroupBox("YOLO Model Class Mapping (head / body / enemy)")
        cls_vbox = QVBoxLayout(grp_cls)

        cls_hdr = QHBoxLayout()
        self._lbl_model_info = QLabel("Model classes:")
        self._lbl_model_info.setStyleSheet("color: #94a3b8; font-size: 11px;")
        btn_reload = QPushButton("Inspect Model")
        btn_reload.clicked.connect(lambda: self._populate_model_classes(silent=False))
        btn_automap = QPushButton("Auto-Map")
        btn_automap.clicked.connect(self._auto_map_table)
        cls_hdr.addWidget(self._lbl_model_info, 1)
        cls_hdr.addWidget(btn_reload)
        cls_hdr.addWidget(btn_automap)
        cls_vbox.addLayout(cls_hdr)

        self._tbl_classes = QTableWidget(0, 3, self)
        self._tbl_classes.setHorizontalHeaderLabels(["Class ID", "Model Label (model.names)", "Assigned Role"])
        self._tbl_classes.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self._tbl_classes.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self._tbl_classes.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self._tbl_classes.verticalHeader().setVisible(False)
        self._tbl_classes.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        cls_vbox.addWidget(self._tbl_classes, 1)

        hint = QLabel("Tip: If all classes are set to Ignore, ClipGuard defaults to class 0 automatically.")
        hint.setStyleSheet("color: #64748b; font-size: 11px;")
        cls_vbox.addWidget(hint)

        self._chk_gpu = QCheckBox("Enable NVIDIA CUDA GPU Acceleration (automatic CPU fallback)")
        cls_vbox.addWidget(self._chk_gpu)

        self._chk_pose = QCheckBox("Enable YOLOv8-Pose 17-Keypoint Skeleton & Limb Tracking")
        cls_vbox.addWidget(self._chk_pose)

        self._chk_cache = QCheckBox("Save sidecar detection cache (~/.clipguard/cache/) for instant reload")
        cls_vbox.addWidget(self._chk_cache)
        root.addWidget(grp_cls, 1)

        # Dialog OK / Cancel
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._save_and_accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    def _make_slider_row(
        self,
        minimum: int,
        maximum: int,
        step: int,
        suffix: str,
        scale: float = 1.0,
        fmt: str = "{:.0f}",
    ) -> tuple[QSlider, QLabel]:
        sld = QSlider(Qt.Orientation.Horizontal, self)
        sld.setRange(minimum, maximum)
        sld.setSingleStep(step)
        sld.setPageStep(step * 4)
        lbl = QLabel(self)
        lbl.setFixedWidth(92)
        lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        lbl.setStyleSheet("font-family: Consolas; color: #e2e8f0;")

        def _upd(val: int) -> None:
            lbl.setText(fmt.format(val * scale) + suffix)

        sld.valueChanged.connect(_upd)
        _upd(minimum)
        return sld, lbl

    def _wrap_slider(self, sld: QSlider, lbl: QLabel) -> QWidget:
        w = QWidget(self)
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        h.addWidget(sld, 1)
        h.addWidget(lbl)
        return w

    def _load_from_config(self) -> None:
        c = self._config
        self._sld_snap_vel.setValue(int(round(c.min_snap_vel)))
        self._sld_snap_dist.setValue(int(round(c.min_snap_dist_px)))
        self._sld_lock_rad.setValue(int(round(c.lock_radius_px * 10.0)))
        self._sld_lock_fr.setValue(int(c.min_lock_frames))
        self._sld_lin.setValue(int(round(c.linearity_thresh * 1000.0)))
        self._sld_graze.setValue(int(round(c.graze_band_px)))
        self._sld_soft_lag.setValue(int(round(c.soft_lock_lag_ms)))
        self._sld_esp_sw.setValue(int(round(c.target_switch_max_ms)))
        self._sld_conf.setValue(int(round(c.yolo_conf * 100.0)))
        self._spn_ox.setValue(int(c.crosshair_offset_x))
        self._spn_oy.setValue(int(c.crosshair_offset_y))
        self._chk_gpu.setChecked(bool(c.use_gpu))
        self._chk_pose.setChecked(bool(c.pose_enabled))
        self._chk_cache.setChecked(bool(c.save_sidecar_cache))

    def _apply_preset_preview(self, preset_name: str) -> None:
        p = PRESETS.get(preset_name)
        if p is None:
            return
        self._sld_snap_vel.setValue(int(round(p.min_snap_vel)))
        self._sld_snap_dist.setValue(int(round(p.min_snap_dist_px)))
        self._sld_lock_rad.setValue(int(round(p.lock_radius_px * 10.0)))
        self._sld_lock_fr.setValue(int(p.min_lock_frames))
        self._sld_lin.setValue(int(round(p.linearity_thresh * 1000.0)))
        self._sld_graze.setValue(int(round(p.graze_band_px)))
        self._sld_soft_lag.setValue(int(round(p.soft_lock_lag_ms)))
        self._sld_esp_sw.setValue(int(round(p.target_switch_max_ms)))
        self._sld_conf.setValue(int(round(p.yolo_conf * 100.0)))

    def _populate_model_classes(self, silent: bool = True) -> None:
        model_path = self._config.model_path.strip()
        if model_path and Path(model_path).exists():
            try:
                self._classes = inspect_model_classes(model_path)
                self._lbl_model_info.setText(
                    f"Loaded {len(self._classes)} classes from {Path(model_path).name}"
                )
            except Exception as exc:
                if not silent:
                    QMessageBox.warning(self, "Model Inspection Error", str(exc))
                self._lbl_model_info.setText(f"Could not inspect {Path(model_path).name}: {exc}")
        elif not self._classes:
            self._lbl_model_info.setText("No model file selected yet (select a .pt or .onnx model in top bar).")

        mapping = self._config.class_mapping
        # Auto-suggest if nothing mapped yet
        if self._classes and not (mapping.head or mapping.body or mapping.enemy):
            mapping = auto_map_classes(self._classes)

        self._rebuild_class_table(mapping)

    def _rebuild_class_table(self, mapping: ClassMapping) -> None:
        self._role_combos.clear()
        sorted_items = sorted(self._classes.items(), key=lambda kv: kv[0])
        self._tbl_classes.setRowCount(len(sorted_items))

        for row, (cls_id, cls_name) in enumerate(sorted_items):
            id_item = QTableWidgetItem(str(cls_id))
            id_item.setFlags(Qt.ItemFlag.ItemIsEnabled)
            id_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

            name_item = QTableWidgetItem(cls_name)
            name_item.setFlags(Qt.ItemFlag.ItemIsEnabled)

            combo = QComboBox(self._tbl_classes)
            combo.addItems(["Ignore", "Head", "Body", "Enemy"])
            role = mapping.role_for_class(cls_id)
            if role == "head":
                combo.setCurrentText("Head")
            elif role == "body":
                combo.setCurrentText("Body")
            elif role == "enemy":
                combo.setCurrentText("Enemy")
            else:
                combo.setCurrentText("Ignore")

            self._tbl_classes.setItem(row, 0, id_item)
            self._tbl_classes.setItem(row, 1, name_item)
            self._tbl_classes.setCellWidget(row, 2, combo)
            self._role_combos[cls_id] = combo

    def _auto_map_table(self) -> None:
        if not self._classes:
            return
        suggested = auto_map_classes(self._classes)
        self._rebuild_class_table(suggested)

    def _save_and_accept(self) -> None:
        c = self._config
        new_conf = round(self._sld_conf.value() * 0.01, 2)
        self.yolo_conf_changed = abs(new_conf - c.yolo_conf) > 1e-3

        new_snap_vel = float(self._sld_snap_vel.value())
        new_snap_dist = float(self._sld_snap_dist.value())
        new_lock_rad = round(self._sld_lock_rad.value() * 0.1, 2)
        new_lock_fr = int(self._sld_lock_fr.value())
        new_lin = round(self._sld_lin.value() * 0.001, 3)
        new_graze = float(self._sld_graze.value())
        new_soft_lag = float(self._sld_soft_lag.value())
        new_esp_sw = float(self._sld_esp_sw.value())

        # Mark preset as Custom if sliders diverge from current named preset
        if c.preset in PRESETS:
            p = PRESETS[c.preset]
            if (
                abs(new_snap_vel - p.min_snap_vel) > 1.0
                or abs(new_snap_dist - p.min_snap_dist_px) > 1.0
                or abs(new_lock_rad - p.lock_radius_px) > 0.05
                or new_lock_fr != p.min_lock_frames
                or abs(new_lin - p.linearity_thresh) > 1e-3
                or abs(new_graze - p.graze_band_px) > 0.5
                or abs(new_soft_lag - p.soft_lock_lag_ms) > 1.0
                or abs(new_esp_sw - p.target_switch_max_ms) > 1.0
            ):
                c.preset = "Custom"

        c.min_snap_vel = new_snap_vel
        c.min_snap_dist_px = new_snap_dist
        c.lock_radius_px = new_lock_rad
        c.min_lock_frames = new_lock_fr
        c.linearity_thresh = new_lin
        c.graze_band_px = new_graze
        c.soft_lock_lag_ms = new_soft_lag
        c.target_switch_max_ms = new_esp_sw
        c.yolo_conf = new_conf
        c.crosshair_offset_x = int(self._spn_ox.value())
        c.crosshair_offset_y = int(self._spn_oy.value())
        c.use_gpu = bool(self._chk_gpu.isChecked())
        c.pose_enabled = bool(self._chk_pose.isChecked())
        c.save_sidecar_cache = bool(self._chk_cache.isChecked())

        if self._role_combos:
            heads: list[int] = []
            bodies: list[int] = []
            enemies: list[int] = []
            for cls_id, combo in sorted(self._role_combos.items()):
                sel = combo.currentText()
                if sel == "Head":
                    heads.append(cls_id)
                elif sel == "Body":
                    bodies.append(cls_id)
                elif sel == "Enemy":
                    enemies.append(cls_id)
            if not (heads or bodies or enemies) and self._classes:
                enemies.append(sorted(self._classes.keys())[0])
            c.class_mapping = ClassMapping(head=heads, body=bodies, enemy=enemies)

        c.save()
        self.accept()
