"""Persistent configuration and heuristic presets for ClipGuard.

Stores user preferences in ``~/.clipguard/config.json`` including last-used YOLO
model path, crosshair calibration offsets, active heuristic preset, fine-tuned
threshold values, and per-model class mappings.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLIPS_DIR = PROJECT_ROOT / "clips"
CONFIG_DIR = Path.home() / ".clipguard"
CONFIG_FILE = CONFIG_DIR / "config.json"


@dataclass
class ThresholdPreset:
    """Kinematic, pose, and closet-cheat heuristic parameters for an anomaly preset."""

    min_snap_vel: float = 2200.0
    min_snap_dist_px: float = 65.0
    snap_hit_radius_px: float = 5.0
    lock_radius_px: float = 8.0
    min_lock_frames: int = 16
    linearity_thresh: float = 0.975
    graze_band_px: float = 38.0
    relock_max_frames: int = 6
    soft_lock_lag_ms: float = 68.0
    target_switch_max_ms: float = 115.0
    yolo_conf: float = 0.35
    yolo_iou: float = 0.45


PRESETS: dict[str, ThresholdPreset] = {
    "Strict": ThresholdPreset(
        min_snap_vel=1650.0,
        min_snap_dist_px=45.0,
        snap_hit_radius_px=5.0,
        lock_radius_px=11.0,
        min_lock_frames=11,
        linearity_thresh=0.955,
        graze_band_px=45.0,
        relock_max_frames=7,
        soft_lock_lag_ms=85.0,
        target_switch_max_ms=135.0,
        yolo_conf=0.30,
        yolo_iou=0.45,
    ),
    "Balanced": ThresholdPreset(
        min_snap_vel=2200.0,
        min_snap_dist_px=65.0,
        snap_hit_radius_px=5.0,
        lock_radius_px=8.0,
        min_lock_frames=16,
        linearity_thresh=0.975,
        graze_band_px=38.0,
        relock_max_frames=6,
        soft_lock_lag_ms=68.0,
        target_switch_max_ms=115.0,
        yolo_conf=0.35,
        yolo_iou=0.45,
    ),
    "Lenient": ThresholdPreset(
        min_snap_vel=3000.0,
        min_snap_dist_px=90.0,
        snap_hit_radius_px=5.0,
        lock_radius_px=5.5,
        min_lock_frames=24,
        linearity_thresh=0.990,
        graze_band_px=28.0,
        relock_max_frames=5,
        soft_lock_lag_ms=50.0,
        target_switch_max_ms=90.0,
        yolo_conf=0.40,
        yolo_iou=0.45,
    ),
}


@dataclass
class ClassMapping:
    """Mapping from semantic FPS target roles to YOLO class indices."""

    head: list[int] = field(default_factory=list)
    body: list[int] = field(default_factory=list)
    enemy: list[int] = field(default_factory=list)

    def active_class_ids(self, available_classes: dict[int, str] | None = None) -> list[int]:
        """Return deduplicated target class indices, defaulting to the first model class if unmapped."""
        combined: list[int] = []
        for idx in (*self.head, *self.body, *self.enemy):
            if idx not in combined:
                combined.append(int(idx))
        if not combined and available_classes:
            first_idx = sorted(available_classes.keys())[0]
            combined.append(int(first_idx))
        return combined

    def role_for_class(self, class_id: int) -> str:
        """Return semantic role ('head', 'body', 'enemy', or 'other') for a class index."""
        if class_id in self.head:
            return "head"
        if class_id in self.body:
            return "body"
        if class_id in self.enemy:
            return "enemy"
        return "other"

    def to_dict(self) -> dict[str, list[int]]:
        return {
            "head": [int(x) for x in self.head],
            "body": [int(x) for x in self.body],
            "enemy": [int(x) for x in self.enemy],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> ClassMapping:
        if not isinstance(data, dict):
            return cls()
        return cls(
            head=[int(x) for x in data.get("head", []) if isinstance(x, (int, float))],
            body=[int(x) for x in data.get("body", []) if isinstance(x, (int, float))],
            enemy=[int(x) for x in data.get("enemy", []) if isinstance(x, (int, float))],
        )


@dataclass
class AppConfig:
    """Persistent application configuration saved to ``~/.clipguard/config.json``."""

    model_path: str = ""
    pose_model_path: str = ""
    pose_enabled: bool = True
    use_gpu: bool = True
    last_video_dir: str = ""
    preset: str = "Balanced"
    crosshair_offset_x: int = 0
    crosshair_offset_y: int = 0

    # Active heuristic parameters
    min_snap_vel: float = 2200.0
    min_snap_dist_px: float = 65.0
    snap_hit_radius_px: float = 5.0
    lock_radius_px: float = 8.0
    min_lock_frames: int = 16
    linearity_thresh: float = 0.975
    graze_band_px: float = 38.0
    relock_max_frames: int = 6
    soft_lock_lag_ms: float = 68.0
    target_switch_max_ms: float = 115.0
    yolo_conf: float = 0.35
    yolo_iou: float = 0.45

    # Active class mapping + per-model saved mappings
    class_mapping: ClassMapping = field(default_factory=ClassMapping)
    saved_model_mappings: dict[str, dict[str, list[int]]] = field(default_factory=dict)

    # Viewport & caching preferences
    show_boxes: bool = True
    show_skeleton: bool = True
    show_trail: bool = True
    show_vector: bool = True
    show_hud: bool = True
    zoom_factor: float = 1.0
    save_sidecar_cache: bool = True
    download_quality: str = "720p60"  # "720p60" (fast scan) | "1080p60" (precision)
    mcp_enabled: bool = True
    mcp_port: int = 8765

    def __post_init__(self) -> None:
        if not self.model_path:
            self.model_path = self._discover_bundled_model()
        if not self.pose_model_path:
            self.pose_model_path = self._discover_bundled_pose_model()

    def apply_preset(self, preset_name: str) -> None:
        """Overwrite kinematic thresholds from a named preset while keeping YOLO conf/offsets."""
        if preset_name not in PRESETS:
            return
        p = PRESETS[preset_name]
        self.preset = preset_name
        self.min_snap_vel = p.min_snap_vel
        self.min_snap_dist_px = p.min_snap_dist_px
        self.snap_hit_radius_px = p.snap_hit_radius_px
        self.lock_radius_px = p.lock_radius_px
        self.min_lock_frames = p.min_lock_frames
        self.linearity_thresh = p.linearity_thresh
        self.graze_band_px = p.graze_band_px
        self.relock_max_frames = p.relock_max_frames
        self.soft_lock_lag_ms = p.soft_lock_lag_ms
        self.target_switch_max_ms = p.target_switch_max_ms

    def remember_model_mapping(self) -> None:
        """Persist current class mapping keyed by normalized model path."""
        if self.model_path:
            key = str(Path(self.model_path).expanduser().resolve())
            self.saved_model_mappings[key] = self.class_mapping.to_dict()

    def restore_model_mapping(self, model_path: str) -> bool:
        """Restore previously saved class mapping for ``model_path`` if one exists."""
        if not model_path:
            return False
        key = str(Path(model_path).expanduser().resolve())
        saved = self.saved_model_mappings.get(key)
        if saved is not None:
            self.class_mapping = ClassMapping.from_dict(saved)
            return True
        return False

    def save(self, path: Path = CONFIG_FILE) -> None:
        """Atomically write configuration JSON to ``~/.clipguard/config.json``."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.remember_model_mapping()
            payload = asdict(self)
            payload["class_mapping"] = self.class_mapping.to_dict()
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_path.replace(path)
        except OSError as exc:
            logger.warning("Failed to save ClipGuard config to %s: %s", path, exc)

    @staticmethod
    def _discover_bundled_model() -> str:
        models_dir = Path(__file__).resolve().parents[1] / "models"
        if models_dir.is_dir():
            for ext in ("*.pt", "*.onnx"):
                matches = sorted(
                    p for p in models_dir.glob(ext) if "pose" not in p.stem.lower()
                )
                if matches:
                    return str(matches[0].resolve())
        return ""

    @staticmethod
    def _discover_bundled_pose_model() -> str:
        models_dir = Path(__file__).resolve().parents[1] / "models"
        if models_dir.is_dir():
            for ext in ("*pose*.pt", "*pose*.onnx"):
                matches = sorted(models_dir.glob(ext))
                if matches:
                    return str(matches[0].resolve())
        return ""

    @classmethod
    def load(cls, path: Path = CONFIG_FILE) -> AppConfig:
        """Load configuration from disk, returning defaults if missing or invalid."""
        if not path.exists():
            cfg = cls(
                model_path=cls._discover_bundled_model(),
                pose_model_path=cls._discover_bundled_pose_model(),
            )
            return cfg
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return cls(
                    model_path=cls._discover_bundled_model(),
                    pose_model_path=cls._discover_bundled_pose_model(),
                )
            mapping = ClassMapping.from_dict(raw.get("class_mapping"))
            preset_name = str(raw.get("preset", "Balanced"))
            if preset_name not in PRESETS and preset_name != "Custom":
                preset_name = "Balanced"
            default_preset = PRESETS.get(preset_name, PRESETS["Balanced"])
            model_path = str(raw.get("model_path", "")) or cls._discover_bundled_model()
            pose_model_path = str(raw.get("pose_model_path", "")) or cls._discover_bundled_pose_model()
            return cls(
                model_path=model_path,
                pose_model_path=pose_model_path,
                pose_enabled=bool(raw.get("pose_enabled", True)),
                use_gpu=bool(raw.get("use_gpu", True)),
                last_video_dir=str(raw.get("last_video_dir", "")),
                preset=preset_name,
                crosshair_offset_x=int(raw.get("crosshair_offset_x", 0)),
                crosshair_offset_y=int(raw.get("crosshair_offset_y", 0)),
                min_snap_vel=float(raw.get("min_snap_vel", default_preset.min_snap_vel)),
                min_snap_dist_px=float(raw.get("min_snap_dist_px", default_preset.min_snap_dist_px)),
                snap_hit_radius_px=float(raw.get("snap_hit_radius_px", default_preset.snap_hit_radius_px)),
                lock_radius_px=float(raw.get("lock_radius_px", default_preset.lock_radius_px)),
                min_lock_frames=int(raw.get("min_lock_frames", default_preset.min_lock_frames)),
                linearity_thresh=float(raw.get("linearity_thresh", default_preset.linearity_thresh)),
                graze_band_px=float(raw.get("graze_band_px", default_preset.graze_band_px)),
                relock_max_frames=int(raw.get("relock_max_frames", default_preset.relock_max_frames)),
                soft_lock_lag_ms=float(raw.get("soft_lock_lag_ms", default_preset.soft_lock_lag_ms)),
                target_switch_max_ms=float(raw.get("target_switch_max_ms", default_preset.target_switch_max_ms)),
                yolo_conf=float(raw.get("yolo_conf", default_preset.yolo_conf)),
                yolo_iou=float(raw.get("yolo_iou", default_preset.yolo_iou)),
                class_mapping=mapping,
                saved_model_mappings={
                    str(k): ClassMapping.from_dict(v).to_dict()
                    for k, v in (raw.get("saved_model_mappings") or {}).items()
                    if isinstance(v, dict)
                },
                show_boxes=bool(raw.get("show_boxes", True)),
                show_skeleton=bool(raw.get("show_skeleton", True)),
                show_trail=bool(raw.get("show_trail", True)),
                show_vector=bool(raw.get("show_vector", True)),
                show_hud=bool(raw.get("show_hud", True)),
                zoom_factor=float(raw.get("zoom_factor", 1.0)),
                save_sidecar_cache=bool(raw.get("save_sidecar_cache", True)),
                download_quality=str(raw.get("download_quality", "720p60"))
                if str(raw.get("download_quality", "720p60")) in ("720p60", "1080p60")
                else "720p60",
                mcp_enabled=bool(raw.get("mcp_enabled", True)),
                mcp_port=max(1024, min(65535, int(raw.get("mcp_port", 8765)))),
            )
        except Exception as exc:
            logger.warning("Corrupted or unreadable config at %s (%s); using defaults.", path, exc)
            return cls()
