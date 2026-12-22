"""End-to-end smoke test for ClipGuard's embedded Streamable HTTP MCP server.

Modes:
1. Self-contained launch (default):
     python tests/test_mcp_smoke.py
   Launches ``MainWindow`` + ``EmbeddedMCPHttpRunner`` in-process, connects a real
   MCP ``ClientSession`` over ``http://127.0.0.1:<port>/mcp``, exercises all control,
   telemetry, forensic event-window, visual frame capture, and verdict tools, and
   asserts that the Qt GUI state updates cleanly without thread errors.

2. Live attach mode (against an already-running ClipGuard desktop window):
     python tests/test_mcp_smoke.py --connect http://127.0.0.1:8765/mcp
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _extract_json(call_result: Any) -> dict[str, Any]:
    assert not call_result.is_error, f"MCP tool returned error: {call_result}"
    for block in call_result.content:
        if hasattr(block, "text") and block.text:
            return json.loads(block.text)
    raise AssertionError(f"No JSON TextContent found in {call_result}")


async def _run_mcp_client_checks(endpoint_url: str) -> dict[str, Any]:
    """Connect over Streamable HTTP and exercise the full ClipGuard MCP review workflow."""
    expected_tools = {
        "get_app_state",
        "list_clips",
        "probe_url",
        "fetch_url",
        "load_clip",
        "load_synthetic_demo",
        "set_trim_range",
        "control_playback",
        "configure_detector",
        "run_analysis",
        "cancel_job",
        "set_event_verdict",
        "get_clip_summary",
        "get_legitbot_profile",
        "get_live_telemetry",
        "get_event_window",
        "capture_viewport_frame",
        "export_report",
    }

    async with streamable_http_client(endpoint_url) as streams:
        read_stream, write_stream = streams[0], streams[1]
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            # 1. Verify full tool catalog
            tools_resp = await session.list_tools()
            tool_names = {t.name for t in tools_resp.tools}
            missing = expected_tools - tool_names
            assert not missing, f"Missing expected MCP tools: {missing}"
            print(f"[1/8] Connected to {endpoint_url} - verified {len(tool_names)} MCP tools.")

            # 2. Read initial state & clips library
            init_state = _extract_json(await session.call_tool("get_app_state", {}))
            clips_lib = _extract_json(await session.call_tool("list_clips", {}))
            assert "job" in init_state and "clips" in clips_lib
            print(f"[2/8] get_app_state() & list_clips() OK ({clips_lib['count']} clip(s) in clips/).")

            # 3. Load synthetic 60 FPS demo clip via MCP (includes classic + closet graze/bone-scan anomalies)
            demo_summary = _extract_json(await session.call_tool("load_synthetic_demo", {}))
            assert demo_summary["analyzed"] is True and demo_summary["risk_score"] >= 60
            assert "behavior_profile" in demo_summary
            legit_prof = _extract_json(await session.call_tool("get_legitbot_profile", {}))
            assert legit_prof["analyzed"] is True
            assert legit_prof["behavior_profile"]["relock_count"] >= 1
            assert legit_prof["behavior_profile"]["bone_switch_count"] >= 1
            print(
                f"[3/8] load_synthetic_demo() & get_legitbot_profile() OK - Risk={demo_summary['risk_score']}/100, "
                f"Counts={demo_summary['active_counts']}, Profile='{legit_prof['behavior_profile']['pattern_summary']}'"
            )

            # 4. Playback control & Trim range manipulation
            seek_state = _extract_json(
                await session.call_tool("control_playback", {"action": "seek", "value": 3.80})
            )
            assert abs(seek_state["playhead_s"] - 3.80) < 0.05
            step_state = _extract_json(
                await session.call_tool("control_playback", {"action": "step_frame", "value": 1})
            )
            assert step_state["playhead_frame"] > seek_state["playhead_frame"]

            trim_res = _extract_json(
                await session.call_tool("set_trim_range", {"start_s": 2.0, "end_s": 9.5, "enabled": True})
            )
            assert trim_res["enabled"] is True and abs(trim_res["span_s"] - 7.5) < 0.1
            # Restore full clip selection
            await session.call_tool("set_trim_range", {"enabled": False})
            print("[4/8] control_playback(seek/step_frame) & set_trim_range() OK.")

            # 5. Re-score via run_analysis(preset="Strict") -> "Balanced"
            strict_sum = _extract_json(
                await session.call_tool("run_analysis", {"preset": "Strict", "force_reanalyze": False})
            )
            bal_sum = _extract_json(
                await session.call_tool("run_analysis", {"preset": "Balanced", "force_reanalyze": False})
            )
            assert strict_sum["risk_score"] >= bal_sum["risk_score"] >= 60
            print(
                f"[5/8] run_analysis() preset re-scoring OK (Strict={strict_sum['risk_score']}, "
                f"Balanced={bal_sum['risk_score']})."
            )

            # 6. Rolling live telemetry (compact + stride) & RED event forensic window
            live_tel = _extract_json(
                await session.call_tool("get_live_telemetry", {"window_s": 1.0, "center_time_s": 3.80})
            )
            assert live_tel["analyzed"] is True and live_tel["frame_count"] >= 40
            assert all("bbox" not in fr for fr in live_tel["frames"]), "Compact default should omit bbox arrays"

            live_strided = _extract_json(
                await session.call_tool(
                    "get_live_telemetry",
                    {"window_s": 1.0, "center_time_s": 3.80, "stride": 3, "include_bbox": True},
                )
            )
            assert live_strided["effective_stride"] == 3
            assert live_strided["frame_count"] < live_tel["frame_count"]
            assert any("bbox" in fr for fr in live_strided["frames"]), "include_bbox=True should include bbox on target frames"

            red_events = [e for e in bal_sum["events"] if e["severity"] == "RED"]
            assert red_events, f"Expected at least one RED flag in {bal_sum['events']}"
            red_id = red_events[0]["event_id"]
            red_peak_f = red_events[0]["peak_frame"]

            ev_win = _extract_json(
                await session.call_tool(
                    "get_event_window",
                    {"event_id": red_id, "pre_s": 0.6, "post_s": 0.4, "stride": 4},
                )
            )
            forensics = ev_win["forensics_1080p_norm"]
            assert forensics["peak_approach_vel_px_s"] > 1200.0
            returned_f_idxs = {fr["frame_idx"] for fr in ev_win["frames"]}
            # Even with stride=4, peak_frame +/- 2 must still be preserved at full rate!
            for pf in range(red_peak_f - 2, red_peak_f + 3):
                assert pf in returned_f_idxs, f"Peak neighborhood frame {pf} dropped under stride=4!"
            print(
                f"[6/10] get_event_window('{red_id}', stride=4) OK - peak_vel={forensics['peak_approach_vel_px_s']} px/s, "
                f"overshoot={forensics['signed_overshoot_px']} px."
            )

            # 7. Visual viewport PNG capture + Rolling 16-PNG Ring-Buffer Pruning
            from app.config import CONFIG_DIR
            from app.mcp.bridge import MAX_CAPTURED_FRAMES

            for k in range(MAX_CAPTURED_FRAMES + 4):
                cap_call = await session.call_tool(
                    "capture_viewport_frame",
                    {
                        "at_time_s": 3.50 + (k * 0.02),
                        "overlay": True,
                        "zoom": 2.0,
                        "include_inline_image": (k == 0),
                    },
                )
                if k == 0:
                    has_img_block = any(getattr(b, "type", "") == "image" for b in cap_call.content)
                    assert has_img_block, "Expected inline ImageContent block when include_inline_image=True"
            cap_meta = _extract_json(cap_call)
            cap_dir = CONFIG_DIR / "captures"
            kept_pngs = list(cap_dir.glob("frame_*.png"))
            assert len(kept_pngs) <= MAX_CAPTURED_FRAMES, (
                f"Expected <= {MAX_CAPTURED_FRAMES} rolling PNGs, found {len(kept_pngs)}"
            )
            print(
                f"[7/10] capture_viewport_frame() + rolling cap ({len(kept_pngs)}/{MAX_CAPTURED_FRAMES} PNGs) OK."
            )

            # 8. Reviewer verdict mutation & risk score update
            verdict_res = _extract_json(
                await session.call_tool(
                    "set_event_verdict",
                    {
                        "event_id": red_id,
                        "verdict": "confirmed",
                        "note": "MCP automated check: 1-frame snap with zero post-hit overshoot.",
                    },
                )
            )
            assert verdict_res["updated_event"]["status"] == "confirmed"
            assert "MCP automated check" in verdict_res["updated_event"]["note"]
            print(
                f"[8/10] set_event_verdict('{red_id}', 'confirmed') OK - Updated Risk={verdict_res['new_risk_score']}/100."
            )

            return {
                "red_event_id": red_id,
                "final_risk_score": verdict_res["new_risk_score"],
            }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ClipGuard Streamable HTTP MCP smoke test")
    parser.add_argument(
        "--connect",
        type=str,
        default="",
        help="Connect to an already-running ClipGuard MCP endpoint (e.g. http://127.0.0.1:8765/mcp).",
    )
    args = parser.parse_args(argv)

    if args.connect:
        asyncio.run(_run_mcp_client_checks(args.connect.strip()))
        print("LIVE ATTACH MCP SMOKE TEST PASSED!")
        return 0

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    import main as cg_main
    from app.config import AppConfig
    from app.ui.main_window import MainWindow

    port = _pick_free_port()
    app = QApplication([sys.argv[0]])
    app.setStyle("Fusion")
    app.setStyleSheet(cg_main.DARK_STYLESHEET)

    cfg = AppConfig(save_sidecar_cache=False, mcp_enabled=True, mcp_port=port)
    cfg.save = lambda *_args, **_kwargs: None  # type: ignore[method-assign]  # Never overwrite ~/.clipguard/config.json in tests
    win = MainWindow(cfg, start_mcp=True, mcp_port=port)
    win.show()
    app.processEvents()

    assert win._mcp_runner.is_running, f"Embedded MCP server failed to start: {win._mcp_runner.last_error}"
    assert f"MCP: ON ({port})" in win._btn_mcp_pill.text()

    outcome: dict[str, Any] = {}
    client_err: list[BaseException] = []

    def _client_worker() -> None:
        try:
            res = asyncio.run(_run_mcp_client_checks(win._mcp_runner.endpoint_url))
            outcome.update(res)
        except BaseException as exc:
            client_err.append(exc)

    th = threading.Thread(target=_client_worker, daemon=True)
    th.start()

    # Pump Qt main event loop while background HTTP client drives the GUI
    t0 = time.perf_counter()
    while th.is_alive():
        app.processEvents()
        time.sleep(0.01)
        if time.perf_counter() - t0 > 90.0:
            win.close()
            raise TimeoutError("MCP smoke test timed out after 90s")
    app.processEvents()

    if client_err:
        win.close()
        raise client_err[0]

    # 9. Verify DNS Rebinding & Cross-Origin Browser Rejection on Loopback Endpoint
    import urllib.error
    import urllib.request

    for bad_hdrs in (
        {"Host": "evil-rebind.attacker.com", "Content-Type": "application/json"},
        {"Origin": "http://localhost:3000", "Content-Type": "application/json"},
    ):
        req = urllib.request.Request(
            win._mcp_runner.endpoint_url,
            data=b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
            headers=bad_hdrs,
            method="POST",
        )
        rejected_code = 0
        try:
            urllib.request.urlopen(req, timeout=3)
        except urllib.error.HTTPError as http_err:
            rejected_code = http_err.code
        assert rejected_code in (400, 403, 421), (
            f"Expected DNS-rebinding/Origin rejection (400/403/421) for {bad_hdrs}, got {rejected_code}"
        )
    print("[9/10] Loopback TransportSecuritySettings (DNS rebinding & cross-origin rejection) OK.")

    # 10. Verify Structured 'busy' Guard When Background QThread Is Active + Shutdown PNG Cleanup
    from PySide6.QtCore import QThread

    class _DummyBusyWorker(QThread):
        def run(self) -> None:
            self.msleep(450)

    dummy_w = _DummyBusyWorker()
    win._subclip_worker = dummy_w
    dummy_w.start()

    async def _check_busy_guards(url: str) -> None:
        async with streamable_http_client(url) as s_pair:
            async with ClientSession(s_pair[0], s_pair[1]) as sess:
                await sess.initialize()
                for tool_n, t_args in (
                    ("set_trim_range", {"start_s": 1.0, "end_s": 5.0}),
                    ("configure_detector", {"preset": "Strict"}),
                    ("run_analysis", {"force_reanalyze": True}),
                ):
                    res_b = _extract_json(await sess.call_tool(tool_n, t_args))
                    assert res_b.get("status") == "busy" and res_b.get("ok") is False, (
                        f"Expected structured busy dict from {tool_n}, got {res_b}"
                    )

    busy_err: list[BaseException] = []

    def _run_busy_thread() -> None:
        try:
            asyncio.run(_check_busy_guards(win._mcp_runner.endpoint_url))
        except BaseException as exc_b:
            busy_err.append(exc_b)

    th_busy = threading.Thread(target=_run_busy_thread, daemon=True)
    th_busy.start()
    while th_busy.is_alive():
        app.processEvents()
        time.sleep(0.01)
    dummy_w.wait(2000)
    win._subclip_worker = None
    if busy_err:
        win.close()
        raise busy_err[0]
    print("[10/10] Concurrent job structured 'busy' guards OK.")

    # Confirm Qt MainWindow widgets actually reflect the MCP mutations
    assert win._analysis is not None
    matched_ui_ev = next(e for e in win._analysis.events if e.event_id == outcome["red_event_id"])
    assert matched_ui_ev.status == "confirmed"
    assert win._analysis.risk_score == outcome["final_risk_score"]

    from app.config import CONFIG_DIR

    win.close()
    app.processEvents()
    assert not win._mcp_runner.is_running, "Embedded MCP server should stop cleanly on MainWindow.close()"
    remaining_pngs = list((CONFIG_DIR / "captures").glob("frame_*.png"))
    assert len(remaining_pngs) == 0, f"Expected 0 temp PNGs after closeEvent, found {len(remaining_pngs)}"

    print("ALL EMBEDDED STREAMABLE HTTP MCP SMOKE & SECURITY TESTS PASSED 100%!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
