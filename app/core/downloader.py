"""URL clip downloader (YouTube, Twitch, Medal, Streamable, etc.) & project clips/ library manager.

Uses ``yt-dlp`` directly in background ``QThread`` workers with:
- FPS-first format selection (``720p60`` Fast Scan default vs. ``1080p60`` Precision),
  strictly preferring ``>= 50 FPS`` streams so 60 FPS temporal snap telemetry is preserved
  without wasting bandwidth on unnecessary 1440p/4K streams.
- Automatic bundled FFmpeg discovery via ``imageio-ffmpeg`` (or system ``PATH``) for DASH
  stream muxing and long-VOD timestamp slicing (``--download-sections``).
- Instant deduplication inside ``clipguard/clips/`` so pasting the same URL twice opens
  the existing local file immediately.
- Library scanning with 16:9 frame thumbnails and cached Risk Score lookup from ``~/.clipguard/cache/``.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal

from app.config import CLIPS_DIR
from app.core.analyzer import (
    SEVERITY_ORANGE,
    SEVERITY_RED,
    SEVERITY_YELLOW,
    FlaggedEvent,
    compute_clip_risk_score,
    sidecar_cache_path,
)
from app.core.video_io import SUPPORTED_VIDEO_EXTENSIONS, extract_video_metadata

logger = logging.getLogger(__name__)

LONG_VOD_THRESHOLD_SEC = 180.0  # Prompt for Start-End slice when remote video exceeds 3 minutes


class _DownloadCancelledError(Exception):
    """Raised inside yt-dlp progress hooks to abort an active download cleanly."""


def resolve_ffmpeg_path() -> str | None:
    """Locate an FFmpeg executable on system PATH or via bundled ``imageio-ffmpeg``.

    Ensures a standard ``ffmpeg.exe`` alias exists in ``clipguard/bin/`` and on ``PATH``
    so ``yt-dlp``'s ``FFmpegFD`` section downloader (``download_ranges``) finds ``ffmpeg`` by name.
    """
    import os

    sys_ff = shutil.which("ffmpeg")
    if sys_ff:
        return sys_ff
    try:
        import imageio_ffmpeg  # type: ignore[import-untyped]

        src_exe = Path(imageio_ffmpeg.get_ffmpeg_exe())
        if src_exe.exists():
            bin_dir = CLIPS_DIR.parent / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            target_name = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
            alias_exe = bin_dir / target_name
            if not alias_exe.exists():
                try:
                    os.link(src_exe, alias_exe)
                except OSError:
                    shutil.copy2(src_exe, alias_exe)
            bin_str = str(bin_dir.resolve())
            if bin_str not in os.environ.get("PATH", "").split(os.pathsep):
                os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
            return str(alias_exe.resolve())
    except Exception:
        pass
    return None


# Bootstrap PATH with bundled ffmpeg.exe prior to any yt_dlp import so FFmpegFD.available() caches True
_BOOTSTRAPPED_FFMPEG = resolve_ffmpeg_path()


def is_probable_url(text: str) -> bool:
    """Return True if ``text`` looks like an HTTP(S) video/clip URL."""
    s = text.strip()
    if not s:
        return False
    parsed = urllib.parse.urlparse(s)
    return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)


def parse_timestamp_token(raw: str) -> float | None:
    """Parse ``90``, ``1m30s``, ``01h02m15s``, ``01:02:15``, or ``02:15`` into seconds."""
    s = raw.strip().lower()
    if not s:
        return None
    if re.fullmatch(r"\d+(\.\d+)?s?", s):
        return float(s.rstrip("s"))

    # Twitch / YouTube HMS token e.g. 1h23m45s or 4m12s
    m_hms = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s?)?", s)
    if m_hms and any(m_hms.groups()):
        h = float(m_hms.group(1) or 0.0)
        m = float(m_hms.group(2) or 0.0)
        sec = float(m_hms.group(3) or 0.0)
        return h * 3600.0 + m * 60.0 + sec

    # Colon-separated HH:MM:SS or MM:SS
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                return float(parts[0]) * 60.0 + float(parts[1])
            if len(parts) == 3:
                return float(parts[0]) * 3600.0 + float(parts[1]) * 60.0 + float(parts[2])
        except ValueError:
            return None
    return None


def format_hms(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS`` (or ``MM:SS`` when under 1 hour)."""
    sec = max(0, int(round(seconds)))
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def extract_url_timestamp(url: str) -> float | None:
    """Extract ``?t=`` / ``&t=`` / ``?start=`` / ``#t=`` timestamp in seconds from YouTube or Twitch URLs."""
    try:
        parsed = urllib.parse.urlparse(url.strip())
        qs = urllib.parse.parse_qs(parsed.query)
        for key in ("t", "start", "time_continue"):
            vals = qs.get(key)
            if vals:
                ts = parse_timestamp_token(vals[0])
                if ts is not None and ts >= 0.0:
                    return ts
        if parsed.fragment:
            frag = parsed.fragment
            if frag.startswith("t="):
                ts = parse_timestamp_token(frag[2:])
                if ts is not None and ts >= 0.0:
                    return ts
    except Exception:
        pass
    return None


def build_ytdlp_format_selector(quality: str = "720p60", has_ffmpeg: bool = True) -> str:
    """Build an FPS-first ``yt-dlp`` format selector prioritizing ``>= 50 FPS`` at ``<= max_height``.

    Why FPS-first:
    A ``720p60`` (or ``480p60``) stream preserves 100% of 60Hz temporal velocity/jerk
    telemetry and matches YOLOv8's ``640`` input width while avoiding massive 1440p/4K
    downloads or destructive ``30 FPS`` fallbacks. Prefers ``avc1`` (H.264) when tied
    so OpenCV random-access seeking is fast.
    """
    max_h = 1080 if "1080" in str(quality) else 720
    if has_ffmpeg:
        return (
            f"bestvideo[height<={max_h}][fps>=50][vcodec^=avc1]+bestaudio[abr<=96]/"
            f"bestvideo[height<={max_h}][fps>=50]+bestaudio[abr<=96]/"
            f"best[height<={max_h}][fps>=50]/"
            f"bestvideo[height<=1080][fps>=50]+bestaudio[abr<=96]/"
            f"bestvideo[height<={max_h}][vcodec^=avc1]+bestaudio[abr<=96]/"
            f"bestvideo[height<={max_h}]+bestaudio[abr<=96]/"
            f"best[height<={max_h}]/best"
        )
    # Single-file fallback if FFmpeg is not available for DASH stream merging
    return (
        f"best[height<={max_h}][fps>=50]/"
        f"bestvideo[height<={max_h}][fps>=50]/"
        f"best[height<={max_h}]/"
        f"bestvideo[height<={max_h}]/best"
    )


def _sanitize_slug(text: str, max_len: int = 36) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", (text or "").strip())
    cleaned = re.sub(r"_+", "_", cleaned).strip("._-")
    return (cleaned[:max_len].rstrip("._-")) or "clip"


def _normalize_platform_name(extractor: str) -> str:
    ex = (extractor or "").lower()
    if "youtube" in ex:
        return "youtube"
    if "twitch" in ex:
        return "twitch"
    if "medal" in ex:
        return "medal"
    if "streamable" in ex:
        return "streamable"
    if "kick" in ex:
        return "kick"
    return _sanitize_slug(ex, max_len=14) or "web"


def build_clip_stem(
    extractor: str,
    uploader: str,
    title: str,
    video_id: str,
    quality: str,
    clip_range: tuple[float, float] | None = None,
) -> str:
    """Create a deterministic, filesystem-safe filename stem for ``clipguard/clips/``."""
    plat = _normalize_platform_name(extractor)
    chan = _sanitize_slug(uploader, max_len=18)
    ttl = _sanitize_slug(title, max_len=28)
    vid = _sanitize_slug(video_id, max_len=20)
    qual = "1080p60" if "1080" in quality else "720p60"
    range_tag = ""
    if clip_range is not None:
        range_tag = f"_{int(round(clip_range[0]))}s-{int(round(clip_range[1]))}s"
    return f"{plat}_{chan}_{ttl}_{vid}_{qual}{range_tag}"


def find_existing_downloaded_clip(
    clips_dir: Path,
    video_id: str,
    quality: str,
    clip_range: tuple[float, float] | None = None,
) -> Path | None:
    """Return existing downloaded video in ``clips_dir`` matching ``(video_id, quality, clip_range)``."""
    if not clips_dir.is_dir() or not video_id:
        return None
    vid_slug = _sanitize_slug(video_id, max_len=20)
    qual = "1080p60" if "1080" in quality else "720p60"
    range_tag = ""
    if clip_range is not None:
        range_tag = f"_{int(round(clip_range[0]))}s-{int(round(clip_range[1]))}s"
    needle = f"_{vid_slug}_{qual}{range_tag}"

    for f in clips_dir.iterdir():
        if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS and needle in f.stem:
            if f.stat().st_size > 1024:
                return f
    return None


@dataclass
class StoryboardTile:
    """Single preview thumbnail extracted from a remote video storyboard prior to download."""

    timestamp_sec: float
    thumbnail_rgb: np.ndarray
    is_gameplay: bool
    label: str  # "GAMEPLAY" | "CAM / MENU"


@dataclass
class RemoteClipInfo:
    """Metadata and pre-download gameplay storyboard scan returned by ``UrlProbeWorker``."""

    url: str
    webpage_url: str
    extractor: str
    platform: str
    video_id: str
    title: str
    uploader: str
    duration_sec: float
    url_timestamp_sec: float | None = None
    storyboard_tiles: list[StoryboardTile] | None = None
    gameplay_ratio: float = 1.0
    suggested_gameplay_start_sec: float | None = None


def _scan_storyboard_gameplay(info: dict[str, Any], dur: float) -> tuple[list[StoryboardTile], float, float | None]:
    """Fetch lightweight YouTube/VOD storyboard sheets (~40 KB) to locate real FPS gameplay before downloading."""
    import urllib.request

    sbs = [
        f
        for f in (info.get("formats") or [])
        if ("storyboard" in str(f.get("format_note", "")).lower() or f.get("ext") == "mhtml")
        and f.get("fragments")
        and f.get("columns")
        and f.get("rows")
    ]
    if not sbs or dur <= 5.0:
        return [], 1.0, None

    sb = sorted(sbs, key=lambda f: int(f.get("width") or 0), reverse=True)[0]
    cols = max(1, int(sb["columns"]))
    rows = max(1, int(sb["rows"]))
    frags = sb["fragments"]

    t_accum = 0.0
    frag_starts: list[float] = []
    for fr in frags:
        frag_starts.append(t_accum)
        t_accum += float(fr.get("duration") or (dur / max(1, len(frags))))

    sheet_indices = sorted(set(np.linspace(0, len(frags) - 1, min(6, len(frags)), dtype=int)))
    raw_pairs: list[tuple[float, np.ndarray, np.ndarray]] = []

    for s_idx in sheet_indices:
        fr = frags[int(s_idx)]
        f_url = fr.get("url")
        if not f_url:
            continue
        try:
            req = urllib.request.Request(str(f_url), headers={"User-Agent": "Mozilla/5.0"})
            raw_bytes = urllib.request.urlopen(req, timeout=6).read()
            sheet = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            continue
        if sheet is None:
            continue
        sh_h, sh_w = sheet.shape[:2]
        tw, th = max(1, sh_w // cols), max(1, sh_h // rows)
        frag_dur = float(fr.get("duration") or (dur / max(1, len(frags))))
        slot_dt = frag_dur / max(1, cols * rows)

        for base_cell in (0, max(0, (cols * rows) // 2 - 1)):
            if base_cell + 1 >= cols * rows:
                continue
            r0, c0 = divmod(base_cell, cols)
            r1, c1 = divmod(base_cell + 1, cols)
            crop0 = sheet[r0 * th : (r0 + 1) * th, c0 * tw : (c0 + 1) * tw]
            crop1 = sheet[r1 * th : (r1 + 1) * th, c1 * tw : (c1 + 1) * tw]
            t_tile = frag_starts[int(s_idx)] + base_cell * slot_dt
            if crop0.size == 0 or crop1.size == 0 or t_tile > dur - 2.0:
                continue
            raw_pairs.append((t_tile, crop0, crop1))

    if not raw_pairs:
        return [], 1.0, None

    # Optional fast ONNX check (if bundled nano ONNX model exists) to catch full-screen talking-head webcams
    ort_det = None
    models_dir = CLIPS_DIR.parent / "models"
    if models_dir.is_dir():
        onnx_cands = sorted(models_dir.glob("*.onnx"))
        if onnx_cands:
            try:
                from app.core.detector import YoloDetector

                ort_det = YoloDetector(onnx_cands[0], conf_thresh=0.32)
            except Exception:
                ort_det = None

    tiles: list[StoryboardTile] = []
    for ts, bgr0, bgr1 in raw_pairs:
        th, tw = bgr0.shape[:2]
        has_talking_cam = False
        if ort_det is not None:
            try:
                xyxy, confs, cls_ids = ort_det._infer_onnx_raw(bgr0)
                for box, cid, cf in zip(xyxy, cls_ids, confs):
                    if cf < 0.35:
                        continue
                    bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
                    if (int(cid) == 7 and (bw > 0.24 * tw or bh > 0.28 * th)) or bw > 0.52 * tw or (bw * bh) > 0.36 * tw * th:
                        has_talking_cam = True
                        break
            except Exception:
                pass

        # Measure ~2s 3D world motion in clean upper-mid gameplay band
        g0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2GRAY)[
            int(th * 0.12) : int(th * 0.68), int(tw * 0.24) : int(tw * 0.86)
        ].astype(np.float32)
        g1 = cv2.cvtColor(bgr1, cv2.COLOR_BGR2GRAY)[
            int(th * 0.12) : int(th * 0.68), int(tw * 0.24) : int(tw * 0.86)
        ].astype(np.float32)
        motion_diff = float(np.mean(np.abs(g1 - g0)))
        tex_std = float(np.std(g0))

        is_gp = (not has_talking_cam) and (motion_diff >= 8.5) and (tex_std >= 18.0)
        thumb_resized = cv2.resize(bgr0, (128, 72), interpolation=cv2.INTER_AREA)
        thumb_rgb = np.ascontiguousarray(cv2.cvtColor(thumb_resized, cv2.COLOR_BGR2RGB))
        tiles.append(
            StoryboardTile(
                timestamp_sec=ts,
                thumbnail_rgb=thumb_rgb,
                is_gameplay=is_gp,
                label="GAMEPLAY" if is_gp else ("WEBCAM" if has_talking_cam else "MENU / STATIC"),
            )
        )

    gp_count = sum(1 for t in tiles if t.is_gameplay)
    gp_ratio = gp_count / float(len(tiles))
    suggested_start = next((t.timestamp_sec for t in tiles if t.is_gameplay), None)
    return tiles, gp_ratio, suggested_start


class UrlProbeWorker(QThread):
    """Background QThread probing a YouTube/Twitch/Medal URL + pre-download storyboard gameplay check."""

    probeFinished = Signal(object)  # RemoteClipInfo
    probeFailed = Signal(str)

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = url.strip()

    def run(self) -> None:
        try:
            import yt_dlp  # type: ignore[import-untyped]

            opts: dict[str, Any] = {
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "skip_download": True,
                "extract_flat": False,
                "socket_timeout": 15,
            }
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(self.url, download=False)
                if info is None:
                    raise RuntimeError("Could not extract metadata from URL.")
                if "entries" in info and info["entries"]:
                    info = next((e for e in info["entries"] if e), info)

            extractor = str(info.get("extractor_key") or info.get("extractor") or "web")
            vid_id = str(info.get("id") or "clip")
            title = str(info.get("title") or vid_id)
            uploader = str(info.get("uploader") or info.get("channel") or info.get("creator") or "creator")
            dur = max(0.0, float(info.get("duration") or 0.0))
            web_url = str(info.get("webpage_url") or self.url)

            sb_tiles, gp_ratio, sug_start = _scan_storyboard_gameplay(info, dur)

            result = RemoteClipInfo(
                url=self.url,
                webpage_url=web_url,
                extractor=extractor,
                platform=_normalize_platform_name(extractor).upper(),
                video_id=vid_id,
                title=title,
                uploader=uploader,
                duration_sec=dur,
                url_timestamp_sec=extract_url_timestamp(self.url),
                storyboard_tiles=sb_tiles,
                gameplay_ratio=gp_ratio,
                suggested_gameplay_start_sec=sug_start,
            )
            self.probeFinished.emit(result)
        except Exception as exc:
            logger.warning("URL probe failed for %s: %s", self.url, exc)
            self.probeFailed.emit(str(exc))


class UrlDownloadWorker(QThread):
    """Background QThread downloading a clip via ``yt-dlp`` into ``clipguard/clips/``."""

    progressChanged = Signal(int, int, str)
    downloadFinished = Signal(str)  # resolved local video path
    downloadFailed = Signal(str)
    downloadCancelled = Signal()

    def __init__(
        self,
        clip_info: RemoteClipInfo,
        quality: str = "720p60",
        clips_dir: Path = CLIPS_DIR,
        clip_range: tuple[float, float] | None = None,
    ) -> None:
        super().__init__()
        self.clip_info = clip_info
        self.quality = quality
        self.clips_dir = Path(clips_dir)
        self.clip_range = clip_range
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def run(self) -> None:
        stem = build_clip_stem(
            extractor=self.clip_info.extractor,
            uploader=self.clip_info.uploader,
            title=self.clip_info.title,
            video_id=self.clip_info.video_id,
            quality=self.quality,
            clip_range=self.clip_range,
        )
        self.clips_dir.mkdir(parents=True, exist_ok=True)

        # Instant local deduplication check
        existing = find_existing_downloaded_clip(
            self.clips_dir, self.clip_info.video_id, self.quality, self.clip_range
        )
        if existing is not None:
            self.progressChanged.emit(100, 100, f"Using cached local clip: {existing.name}")
            self.downloadFinished.emit(str(existing.resolve()))
            return

        ffmpeg_exe = resolve_ffmpeg_path()
        fmt_selector = build_ytdlp_format_selector(self.quality, has_ffmpeg=(ffmpeg_exe is not None))
        outtmpl = str(self.clips_dir / f"{stem}.%(ext)s")

        def _progress_hook(d: dict[str, Any]) -> None:
            if self._cancel_requested:
                raise _DownloadCancelledError("Download cancelled by user.")
            status = d.get("status")
            if status == "downloading":
                downloaded = float(d.get("downloaded_bytes") or 0.0)
                total = float(d.get("total_bytes") or d.get("total_bytes_estimate") or 0.0)
                spd = float(d.get("speed") or 0.0)
                spd_str = f"{spd / (1024 * 1024):.1f} MB/s" if spd > 0 else "..."
                if total > 0:
                    pct = int(round(min(99.0, (downloaded / total) * 100.0)))
                    mb_done = downloaded / (1024 * 1024)
                    mb_tot = total / (1024 * 1024)
                    self.progressChanged.emit(
                        pct, 100, f"Downloading {self.quality}: {mb_done:.1f}/{mb_tot:.1f} MB ({spd_str})"
                    )
                else:
                    mb_done = downloaded / (1024 * 1024)
                    self.progressChanged.emit(50, 100, f"Downloading {self.quality}: {mb_done:.1f} MB ({spd_str})")
            elif status == "finished":
                self.progressChanged.emit(99, 100, "Finalizing container...")

        try:
            import yt_dlp  # type: ignore[import-untyped]

            opts: dict[str, Any] = {
                "format": fmt_selector,
                "outtmpl": outtmpl,
                "noplaylist": True,
                "quiet": True,
                "no_warnings": True,
                "progress_hooks": [_progress_hook],
                "socket_timeout": 20,
                "retries": 3,
            }
            if ffmpeg_exe is not None:
                opts["ffmpeg_location"] = ffmpeg_exe
                opts["merge_output_format"] = "mp4"
                if self.clip_range is not None:
                    from yt_dlp.utils import download_range_func  # type: ignore[import-untyped]

                    s_sec, e_sec = self.clip_range
                    opts["download_ranges"] = download_range_func(None, [(float(s_sec), float(e_sec))])
                    opts["force_keyframes_at_cuts"] = True

            self.progressChanged.emit(2, 100, f"Fetching {self.clip_info.platform} ({self.quality})...")
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([self.clip_info.url])

            if self._cancel_requested:
                raise _DownloadCancelledError("Download cancelled by user.")

            # Resolve final output file written by yt-dlp
            final_file: Path | None = None
            for cand in sorted(self.clips_dir.glob(f"{stem}.*")):
                if cand.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS and cand.stat().st_size > 1024:
                    final_file = cand
                    break

            if final_file is None:
                raise RuntimeError("Download finished, but output media file was not found in clips/.")

            # Write companion clip metadata sidecar for rich Playlist display
            meta_sidecar = final_file.with_suffix(".clipmeta.json")
            meta_payload = {
                "title": self.clip_info.title,
                "uploader": self.clip_info.uploader,
                "platform": self.clip_info.platform,
                "video_id": self.clip_info.video_id,
                "webpage_url": self.clip_info.webpage_url,
                "quality": self.quality,
                "clip_range": list(self.clip_range) if self.clip_range else None,
            }
            try:
                meta_sidecar.write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")
            except OSError:
                pass

            self.downloadFinished.emit(str(final_file.resolve()))
        except _DownloadCancelledError:
            self._cleanup_partial_files(stem)
            self.downloadCancelled.emit()
        except Exception as exc:
            if self._cancel_requested:
                self._cleanup_partial_files(stem)
                self.downloadCancelled.emit()
                return
            logger.exception("Clip download failed")
            self._cleanup_partial_files(stem)
            self.downloadFailed.emit(str(exc))

    def _cleanup_partial_files(self, stem: str) -> None:
        if not self.clips_dir.is_dir():
            return
        for f in self.clips_dir.glob(f"{stem}*"):
            if f.suffix.lower() in (".part", ".ytdl", ".temp") or f.name.endswith(".part"):
                try:
                    f.unlink(missing_ok=True)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# Project clips/ Folder Scanner & Cached Risk Lookup
# ---------------------------------------------------------------------------


@dataclass
class ClipLibraryItem:
    """Metadata, thumbnail, and cached anomaly summary for a video in ``clipguard/clips/``."""

    path: Path
    title: str
    uploader: str
    platform: str
    webpage_url: str
    width: int
    height: int
    fps: float
    duration_sec: float
    size_mb: float
    mtime: float
    thumbnail_rgb: np.ndarray | None
    analyzed: bool = False
    risk_score: int = 0
    red_count: int = 0
    orange_count: int = 0
    yellow_count: int = 0


def count_videos_in_folder(clips_dir: Path = CLIPS_DIR) -> int:
    """Fast non-decoding count of valid video files inside ``clipguard/clips/``."""
    if not clips_dir.is_dir():
        return 0
    return sum(
        1
        for f in clips_dir.iterdir()
        if f.is_file() and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS and not f.name.endswith(".part")
    )


def _grab_thumbnail_rgb(video_path: Path, thumb_w: int = 112, thumb_h: int = 63) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if total > 10:
            cap.set(cv2.CAP_PROP_POS_FRAMES, float(min(total // 4, 45)))
        ok, bgr = cap.read()
        if not ok or bgr is None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0.0)
            ok, bgr = cap.read()
        if not ok or bgr is None:
            return None
        resized = cv2.resize(bgr, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()


def scan_clips_folder(clips_dir: Path = CLIPS_DIR) -> list[ClipLibraryItem]:
    """Scan ``clipguard/clips/`` newest-first and enrich with thumbnails + cached Risk Scores."""
    if not clips_dir.is_dir():
        return []

    files = [
        f
        for f in clips_dir.iterdir()
        if f.is_file()
        and f.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
        and not f.name.endswith(".part")
        and f.stat().st_size > 0
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    items: list[ClipLibraryItem] = []
    for vf in files:
        stat = vf.stat()
        size_mb = stat.st_size / (1024.0 * 1024.0)

        # Default metadata from filename, overridden by .clipmeta.json if downloaded via ClipGuard
        title = vf.stem
        uploader = ""
        platform = "LOCAL"
        webpage_url = ""
        meta_file = vf.with_suffix(".clipmeta.json")
        if meta_file.exists():
            try:
                mdata = json.loads(meta_file.read_text(encoding="utf-8"))
                title = str(mdata.get("title") or title)
                uploader = str(mdata.get("uploader") or "")
                platform = str(mdata.get("platform") or "WEB")
                webpage_url = str(mdata.get("webpage_url") or "")
            except Exception:
                pass

        try:
            vmeta = extract_video_metadata(vf)
            width, height, fps, dur = vmeta.width, vmeta.height, vmeta.fps, vmeta.duration_sec
        except Exception:
            width, height, fps, dur = 0, 0, 60.0, 0.0

        thumb = _grab_thumbnail_rgb(vf)

        # Read cached analysis result if already analyzed earlier
        analyzed = False
        risk_score = 0
        r_cnt = o_cnt = y_cnt = 0
        cpath = sidecar_cache_path(vf)
        if cpath.exists():
            try:
                cdata = json.loads(cpath.read_text(encoding="utf-8"))
                evs = [FlaggedEvent.from_dict(e) for e in cdata.get("events", [])]
                raw_list = cdata.get("raw_frames") or []
                analyzed = True
                if len(raw_list) >= 2:
                    t_span = float(raw_list[-1].get("timestamp", 0.0)) - float(raw_list[0].get("timestamp", 0.0))
                    eff_dur = max(1.0 / max(fps, 1.0), t_span + (1.0 / max(fps, 1.0)))
                else:
                    eff_dur = dur if dur > 0 else (len(raw_list) / max(fps, 1.0))
                risk_score = compute_clip_risk_score(evs, eff_dur)
                for ev in evs:
                    if ev.status == "false_positive":
                        continue
                    if ev.severity == SEVERITY_RED:
                        r_cnt += 1
                    elif ev.severity == SEVERITY_ORANGE:
                        o_cnt += 1
                    elif ev.severity == SEVERITY_YELLOW:
                        y_cnt += 1
            except Exception:
                pass

        items.append(
            ClipLibraryItem(
                path=vf.resolve(),
                title=title,
                uploader=uploader,
                platform=platform,
                webpage_url=webpage_url,
                width=width,
                height=height,
                fps=fps,
                duration_sec=dur,
                size_mb=size_mb,
                mtime=stat.st_mtime,
                thumbnail_rgb=thumb,
                analyzed=analyzed,
                risk_score=risk_score,
                red_count=r_cnt,
                orange_count=o_cnt,
                yellow_count=y_cnt,
            )
        )

    return items
