"""Embedded Streamable HTTP MCP server (`MCPServer` v2) for live ClipGuard agent control.

Exposes a stateless Streamable HTTP endpoint bound strictly to ``127.0.0.1:<port>/mcp``
inside a clean background daemon thread so VS Code / IDE agents can drive playback,
download/trim clips, run YOLO + kinematic analysis, read per-frame telemetry, inspect
forensic event windows, capture annotated PNG frames, and record review verdicts.
"""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import time
from typing import Any

import uvicorn
from mcp.server.mcpserver import Image, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ImageContent, TextContent

from app.mcp.bridge import MCPBridge

logger = logging.getLogger(__name__)

SERVER_INSTRUCTIONS = (
    "ClipGuard is a live Windows desktop FPS aim-anomaly anti-cheat review desk. "
    "Use get_app_state() and list_clips() to inspect the desk, load_clip() or fetch_url() "
    "(or load_synthetic_demo()) to open gameplay, set_trim_range() to focus on a 15s-60s "
    "engagement, run_analysis() to execute YOLOv8 + ByteTrack + kinematic scoring, "
    "get_clip_summary() and get_event_window() to evaluate human vs. aimbot kinematics "
    "(velocity, deceleration drop ratio, overshoot, linearity, lock streak, and encoder "
    "duplicate frames), capture_viewport_frame() to visually verify bounding boxes and "
    "crosshair alignment, and set_event_verdict() to record confirmed or false_positive "
    "verdicts with forensic notes."
)


class _BackgroundUvicornServer(uvicorn.Server):
    """Uvicorn server subclass disabling OS signal-handler installation on worker threads."""

    def install_signal_handlers(self) -> None:
        return


def build_clipguard_mcp_server(bridge: MCPBridge) -> MCPServer:
    """Create and register all ClipGuard forensic review tools on an ``MCPServer`` instance."""
    mcp = MCPServer(
        name="clipguard",
        title="ClipGuard Anti-Cheat Review Desk",
        instructions=SERVER_INSTRUCTIONS,
        version="1.0.0",
        log_level="WARNING",
    )

    # -------------------------------------------------------------------
    # 1. State, Library & Clip Loading
    # -------------------------------------------------------------------

    @mcp.tool(description="Get live ClipGuard GUI state: loaded clip, FPS/eff_fps, playhead, speed, zoom, trim [in, out], model, preset, thresholds, risk score, and background job status.")
    def get_app_state() -> dict[str, Any]:
        return bridge.read_app_state()

    @mcp.tool(description="List all gameplay clips in clipguard/clips/ with resolution, FPS, duration, MB size, and cached Risk Score / flag counts.")
    def list_clips() -> dict[str, Any]:
        return bridge.list_clips_library()

    @mcp.tool(description="Probe a YouTube, Twitch, Medal.tv, or Streamable URL before downloading: returns title, duration, gameplay_ratio, and storyboard GAMEPLAY vs WEBCAM/MENU timestamps.")
    async def probe_url(url: str) -> dict[str, Any]:
        return await bridge.probe_url_async(url=url)

    @mcp.tool(description="Download a 60 FPS clip via yt-dlp into clipguard/clips/ (deduplicating automatically) and load it into the player. Supports start_s/end_s slicing for long VODs.")
    async def fetch_url(
        url: str,
        quality: str = "720p60",
        start_s: float | None = None,
        end_s: float | None = None,
        auto_slice_long_vod: bool = True,
        auto_load: bool = True,
    ) -> dict[str, Any]:
        return await bridge.fetch_url_async(
            url=url,
            quality=quality,
            start_s=start_s,
            end_s=end_s,
            auto_slice_long_vod=auto_slice_long_vod,
            auto_load=auto_load,
        )

    @mcp.tool(description="Open a local video file (full path or filename inside clipguard/clips/) in the live ClipGuard player.")
    async def load_clip(path: str) -> dict[str, Any]:
        return await bridge.load_clip_async(path)

    @mcp.tool(description="Generate and load ClipGuard's built-in 60 FPS synthetic target-range demo clip with ground-truth RED, ORANGE, and YELLOW aim anomalies.")
    async def load_synthetic_demo() -> dict[str, Any]:
        return await bridge.load_synthetic_demo_async()

    @mcp.tool(description="Set or toggle the timeline [IN, OUT] clip trim selection handles (in seconds) so analysis focuses on a specific engagement window.")
    async def set_trim_range(
        start_s: float | None = None,
        end_s: float | None = None,
        enabled: bool = True,
    ) -> dict[str, Any]:
        return await bridge.set_trim_range_async(start_s=start_s, end_s=end_s, enabled=enabled)

    # -------------------------------------------------------------------
    # 2. Playback, Detector Configuration & Analysis Control
    # -------------------------------------------------------------------

    @mcp.tool(description="Control video playback on the live review desk. Actions: 'play', 'pause', 'toggle', 'seek' (value=sec), 'step_frame' (value=delta frames, e.g. 1 or -1), 'set_speed' (0.1..2.0), 'set_zoom' (1, 2, 4), 'loop_ab' (loop_a_s, loop_b_s), 'clear_loop', 'jump_next_flag', 'jump_prev_flag'.")
    async def control_playback(
        action: str,
        value: float | None = None,
        loop_a_s: float | None = None,
        loop_b_s: float | None = None,
    ) -> dict[str, Any]:
        return await bridge.control_playback_async(
            action=action,
            value=value,
            loop_a_s=loop_a_s,
            loop_b_s=loop_b_s,
        )

    @mcp.tool(description="Update heuristic preset ('Strict', 'Balanced', 'Lenient'), fine-grained kinematic/closet thresholds (including graze_band_px, soft_lock_lag_ms, target_switch_max_ms), GPU/Pose toggles, crosshair X/Y offset, or viewport overlay toggles; instantly re-scores cached detections.")
    async def configure_detector(
        preset: str | None = None,
        min_snap_vel: float | None = None,
        min_snap_dist_px: float | None = None,
        lock_radius_px: float | None = None,
        min_lock_frames: int | None = None,
        linearity_thresh: float | None = None,
        graze_band_px: float | None = None,
        soft_lock_lag_ms: float | None = None,
        target_switch_max_ms: float | None = None,
        yolo_conf: float | None = None,
        pose_enabled: bool | None = None,
        use_gpu: bool | None = None,
        crosshair_offset_x: int | None = None,
        crosshair_offset_y: int | None = None,
        show_boxes: bool | None = None,
        show_skeleton: bool | None = None,
        show_trail: bool | None = None,
        show_vector: bool | None = None,
        show_hud: bool | None = None,
    ) -> dict[str, Any]:
        thresh: dict[str, float] = {}
        if min_snap_vel is not None:
            thresh["min_snap_vel"] = float(min_snap_vel)
        if min_snap_dist_px is not None:
            thresh["min_snap_dist_px"] = float(min_snap_dist_px)
        if lock_radius_px is not None:
            thresh["lock_radius_px"] = float(lock_radius_px)
        if min_lock_frames is not None:
            thresh["min_lock_frames"] = float(min_lock_frames)
        if linearity_thresh is not None:
            thresh["linearity_thresh"] = float(linearity_thresh)
        if graze_band_px is not None:
            thresh["graze_band_px"] = float(graze_band_px)
        if soft_lock_lag_ms is not None:
            thresh["soft_lock_lag_ms"] = float(soft_lock_lag_ms)
        if target_switch_max_ms is not None:
            thresh["target_switch_max_ms"] = float(target_switch_max_ms)
        if yolo_conf is not None:
            thresh["yolo_conf"] = float(yolo_conf)

        overlays: dict[str, bool] = {}
        if show_boxes is not None:
            overlays["boxes"] = bool(show_boxes)
        if show_skeleton is not None:
            overlays["skeleton"] = bool(show_skeleton)
        if show_trail is not None:
            overlays["aim_trail"] = bool(show_trail)
        if show_vector is not None:
            overlays["target_vector"] = bool(show_vector)
        if show_hud is not None:
            overlays["live_hud"] = bool(show_hud)

        return await bridge.configure_detector_async(
            preset=preset,
            thresholds=thresh or None,
            crosshair_offset_x=crosshair_offset_x,
            crosshair_offset_y=crosshair_offset_y,
            overlays=overlays or None,
            pose_enabled=pose_enabled,
            use_gpu=use_gpu,
        )

    @mcp.tool(description="Run YOLOv8 + ByteTrack + kinematic anomaly analysis on the loaded clip (or active [IN, OUT] trim range) and return the scored clip summary.")
    async def run_analysis(
        preset: str | None = None,
        thresholds: dict[str, float] | None = None,
        force_reanalyze: bool = False,
        wait: bool = True,
    ) -> dict[str, Any]:
        return await bridge.run_analysis_async(
            preset=preset,
            thresholds=thresholds,
            force_reanalyze=force_reanalyze,
            wait=wait,
        )

    @mcp.tool(description="Cancel any currently running analysis, download, or MP4 export job.")
    async def cancel_job() -> dict[str, Any]:
        return await bridge.cancel_job_async()

    @mcp.tool(description="Set reviewer verdict ('confirmed', 'false_positive', or 'unreviewed') and reasoning note on a flagged event, updating the Inspector UI and recomputing Clip Risk Score.")
    async def set_event_verdict(
        event_id: str,
        verdict: str,
        note: str = "",
        focus_in_player: bool = False,
    ) -> dict[str, Any]:
        return await bridge.set_event_verdict_async(
            event_id=event_id,
            verdict=verdict,
            note=note,
            focus_in_player=focus_in_player,
        )

    # -------------------------------------------------------------------
    # 3. Real-Time Telemetry, Forensics, Visual Capture & Export
    # -------------------------------------------------------------------

    @mcp.tool(description="Get overall Clip Risk Score (0-100), verdict tier, RED/ORANGE/YELLOW counts, effective FPS, statistical legitbot behavior_profile, and all flagged events.")
    def get_clip_summary(
        severity_filter: str = "ALL",
        include_false_positives: bool = True,
    ) -> dict[str, Any]:
        return bridge.read_clip_summary(
            severity_filter=severity_filter,
            include_false_positives=include_false_positives,
        )

    @mcp.tool(description="Get the clip-wide humanized/closet aimbot statistical profile: fast flick count, average graze distance (mean/std/CV), J-hook relock rate & shot sync count, skeleton bone dwell breakdown, shoulder-to-shoulder bone hops, strafe-reversal phase lag (ms), and ESP auto-switch latency.")
    def get_legitbot_profile() -> dict[str, Any]:
        return bridge.read_legitbot_profile()

    @mcp.tool(description="Read compact rolling per-frame kinematic telemetry around the current playhead (or center_time_s). Use stride (e.g. 2 or 3) or max_frames to keep context light; set include_bbox=True only when raw bbox coordinates are needed.")
    def get_live_telemetry(
        window_s: float = 2.0,
        center_time_s: float | None = None,
        stride: int = 1,
        max_frames: int = 120,
        include_bbox: bool = False,
    ) -> dict[str, Any]:
        return bridge.read_live_telemetry(
            window_s=window_s,
            center_time_s=center_time_s,
            stride=stride,
            max_frames=max_frames,
            include_bbox=include_bbox,
        )

    @mcp.tool(description="Extract the frame-by-frame kinematic trace and 1080p-normalized forensic diagnostics around a flagged event_id. Preserves full-rate frames around peak_frame even when stride > 1.")
    def get_event_window(
        event_id: str,
        pre_s: float = 1.0,
        post_s: float = 0.5,
        stride: int = 1,
        max_frames: int = 90,
        include_bbox: bool = False,
    ) -> dict[str, Any]:
        return bridge.read_event_window(
            event_id=event_id,
            pre_s=pre_s,
            post_s=post_s,
            stride=stride,
            max_frames=max_frames,
            include_bbox=include_bbox,
        )

    @mcp.tool(description="Capture a PNG snapshot of the video frame at at_time_s (or current playhead) with forensic overlays (boxes, aim trail, target vector, HUD) and optional 2x/4x crosshair zoom. Set include_inline_image=True to also return the PNG inline for vision inspection.")
    async def capture_viewport_frame(
        at_time_s: float | None = None,
        overlay: bool = True,
        zoom: float | None = None,
        sync_playhead: bool = False,
        include_inline_image: bool = False,
    ) -> list[TextContent | ImageContent]:
        meta = await bridge.capture_viewport_frame_async(
            at_time_s=at_time_s,
            overlay=overlay,
            zoom=zoom,
            sync_playhead=sync_playhead,
        )
        blocks: list[TextContent | ImageContent] = [
            TextContent(type="text", text=json.dumps(meta, indent=2))
        ]
        if include_inline_image:
            blocks.append(Image(path=meta["path"]).to_image_content())
        return blocks

    @mcp.tool(description="Export a forensic JSON report ('json') or annotated highlight clip ('mp4') for the currently analyzed clip.")
    async def export_report(
        format: str = "json",
        output_path: str | None = None,
        highlights_only: bool = True,
        include_frame_telemetry: bool = False,
    ) -> dict[str, Any]:
        return await bridge.export_report_async(
            fmt=format,
            output_path=output_path,
            highlights_only=highlights_only,
            include_frame_telemetry=include_frame_telemetry,
        )

    return mcp


def _is_local_port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


class EmbeddedMCPHttpRunner:
    """Manages the lifecycle of ClipGuard's embedded ``127.0.0.1`` Streamable HTTP MCP server."""

    def __init__(self, bridge: MCPBridge, port: int = 8765, host: str = "127.0.0.1") -> None:
        self.bridge = bridge
        self.host = "127.0.0.1" if host != "127.0.0.1" else host  # Strictly bind localhost only
        self.port = int(port)
        self._mcp_server: MCPServer | None = None
        self._uvicorn_server: _BackgroundUvicornServer | None = None
        self._thread: threading.Thread | None = None
        self.last_error: str = ""

    @property
    def endpoint_url(self) -> str:
        return f"http://{self.host}:{self.port}/mcp"

    @property
    def is_running(self) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
            and self._uvicorn_server is not None
            and bool(self._uvicorn_server.started)
        )

    def start(self, port: int | None = None, wait_ready_sec: float = 4.0) -> bool:
        """Start the Streamable HTTP MCP server in a daemon thread and verify socket readiness."""
        if self.is_running:
            if port is None or int(port) == self.port:
                return True
            self.stop()

        if port is not None:
            self.port = int(port)

        self.last_error = ""
        if not _is_local_port_free(self.host, self.port):
            self.last_error = f"Port {self.port} is already in use on {self.host}."
            logger.warning("ClipGuard MCP server could not bind %s:%d (%s)", self.host, self.port, self.last_error)
            return False

        # Strictly enforce DNS rebinding & port-pinned Origin validation on loopback
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=[f"127.0.0.1:{self.port}", f"localhost:{self.port}", f"[::1]:{self.port}"],
            allowed_origins=[
                f"http://127.0.0.1:{self.port}",
                f"http://localhost:{self.port}",
                f"http://[::1]:{self.port}",
            ],
        )

        mcp_srv = build_clipguard_mcp_server(self.bridge)
        starlette_app = mcp_srv.streamable_http_app(
            streamable_http_path="/mcp",
            stateless_http=True,
            transport_security=security,
            host=self.host,
        )
        uv_cfg = uvicorn.Config(
            starlette_app,
            host=self.host,
            port=self.port,
            log_config=None,
            access_log=False,
            log_level="warning",
        )
        uv_srv = _BackgroundUvicornServer(uv_cfg)
        self._mcp_server = mcp_srv
        self._uvicorn_server = uv_srv

        def _thread_main() -> None:
            try:
                asyncio.run(uv_srv.serve())
            except Exception as exc:
                self.last_error = str(exc)
                logger.warning("Embedded MCP HTTP server exited with error: %s", exc)

        self._thread = threading.Thread(target=_thread_main, name="ClipGuard-MCP-HTTP", daemon=True)
        self._thread.start()

        deadline = time.perf_counter() + wait_ready_sec
        while time.perf_counter() < deadline:
            if uv_srv.started:
                logger.info("ClipGuard MCP Streamable HTTP server listening at %s", self.endpoint_url)
                return True
            if not self._thread.is_alive():
                break
            time.sleep(0.02)

        if not uv_srv.started:
            self.last_error = self.last_error or f"Timed out waiting for MCP server on {self.endpoint_url}"
            self.stop()
            return False
        return True

    def stop(self, timeout_sec: float = 2.5) -> None:
        """Signal Uvicorn to exit cleanly and join the background worker thread."""
        if self._uvicorn_server is not None:
            self._uvicorn_server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout_sec)
        self._thread = None
        self._uvicorn_server = None
        self._mcp_server = None
