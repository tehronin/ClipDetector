# ClipGuard — FPS Anti-Cheat Review Desk

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Qt6 PySide6](https://img.shields.io/badge/GUI-PySide6%20%28Qt6%29-41CD52?logo=qt&logoColor=white)
![CUDA Accelerated](https://img.shields.io/badge/GPU-NVIDIA%20CUDA%20%7C%20ONNX-76B900?logo=nvidia&logoColor=white)
![Vision YOLOv8 + Pose + ByteTrack](https://img.shields.io/badge/Vision-YOLOv8%20%7C%20YOLOv8--Pose%20%7C%20ByteTrack-2563EB)
![MCP Streamable HTTP](https://img.shields.io/badge/MCP%20v2-Streamable%20HTTP-10B981)
![Platform Windows](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D6?logo=windows&logoColor=white)

**ClipGuard** is a native Windows desktop **FPS aim-anomaly detector and forensic anti-cheat review desk** built to catch both blatant aimbots and sophisticated humanized "closet" cheats.

Built for anti-cheat analysts, tournament admins, and competitive reviewers, ClipGuard ingests local gameplay recordings or **YouTube / Twitch / Medal.tv 60 FPS streams**, tracks enemy hitboxes and **9-bone character skeletons** frame-by-frame with **CUDA-accelerated YOLOv8 (`.pt` / `.onnx`) + YOLOv8-Pose + ByteTrack**, computes resolution- and framerate-normalized **aim kinematics & multi-flick statistical profiles**, and surfaces suspicious mechanical behavior on a synchronized 60 FPS telemetry workstation—complete with an embedded **Model Context Protocol (MCP)** server so AI coding/review agents can drive the live desk alongside a human reviewer.

![ClipGuard 4-Zone Anti-Cheat Review Desk](./assets/clipguard_gui.png)

---

## What Is ClipGuard?

Reviewing suspect FPS clips by eye at `0.25x` playback on YouTube or VLC makes it easy to confuse snappy high-sensitivity human wrist flicks (which naturally curve and micro-overshoot) with modern "closet" legitbots—such as **magnet graze-and-relock assist**, **deadzone soft-locks**, **shoulder-to-shoulder / limb bone scanning**, and **ESP aimkey target-switching**—especially once high-refresh gameplay (`144–360+ FPS`) is downsampled into a `60 FPS` stream.

**ClipGuard** turns subjective "eye tests" into measurable, frame-accurate kinematic & statistical evidence:
- **Tracks 3D targets & 9-bone character skeletons** (`head`, `neck`, `chest`, `left_shoulder`, `right_shoulder`, `left_limb`, `right_limb`, `pelvis`, `legs`) relative to the calibrated crosshair while automatically rejecting 2D streamer webcams, corner Picture-in-Picture facecams, minimaps, and non-combat objects (`smoke`, `fire`, `weapons`).
- **Compensates for camera rotation, muzzle-flash shot spikes & stream encoding artifacts**, including OBS dropped/duplicate encoder frames (`30-in-60` uploads), variable-framerate (`VFR`) jitter, and behind-cover silhouette occlusion.
- **Flags both single-event anomalies and clip-wide statistical legitbot signatures** across three forensic tiers (**RED**, **ORANGE**, **YELLOW**) with an overall **`0–100` Clip Risk Score**, a **`0–100` Closet Suspicion Index**, synchronized velocity/distance graphs, `2x–4x` crosshair magnification, reviewer verdicts, and one-click annotated MP4/JSON evidence export.

---

## Key Features

### 1. 4-Zone Dark-Mode Review Desk
- **Hardware-Accelerated `libmpv` Viewport + `QPainter` Frame Inspector:** Renders live playback overlays (`Boxes`, `Skeleton`, `Aim Trail`, `Target Vector`, `Live HUD` with active `[BONE]` readout) directly inside `libmpv`'s native `ASS/OSD` swapchain (avoiding Win32 `HWND` transparency clipping) and seamlessly switches to an anti-aliased `QPainter` canvas with **`1x` / `2x` / `4x` Center Zoom** when paused or frame-stepping (`<1f` / `1f>`). Includes an automatic OpenCV playback fallback if `libmpv-2.dll` is not installed.
- **Right Forensic Inspector & Legitbot Profile Card:** Color-coded **Clip Risk Score (`0–100`)**, live **Legitbot / Flick Profile** readout (average graze distance `mean +/- std px`, J-hook relock rate, shot-synced relocks, off-center bone %, bone hops, strafe-reversal lag `ms`, and target-switch latency), severity filter pills (`All` / `Red` / `Orange` / `Yellow`), click-to-review auto-pre-roll (`event_time - 1.5s` @ `0.25x` speed), and per-event **[Confirm]**, **[False Positive]**, and reviewer note persistence.
- **Synchronized 60 FPS Telemetry & Scrubber:** Custom timeline scrub bar with severity tick markers, `[A / B]` loop controls, and a dual-axis **PyQtGraph** panel plotting **Crosshair Velocity (`px/s`)** and **Bone/Target Distance (`px`)** vs. Time with a clickable playhead cursor.

### 2. Multi-Bone Pose & Closet-Cheat Statistical Engine (CUDA Accelerated)
- **CUDA + 9-Bone Hybrid Skeleton Tracking:** Runs YOLOv8 object detection (`sunxds`) + cropped-ROI **YOLOv8-Pose (`yolov8n-pose.pt`)** 17-keypoint estimation on NVIDIA CUDA GPUs (with automatic CPU fallback) fused with a head-locked anatomical FPS rig (`head`, `neck`, `chest`, `left_shoulder`, `right_shoulder`, `left_limb`, `right_limb`, `pelvis`, `legs`).
- **🔴 RED (`HARD SNAP` / `ZERO-JERK STOP` / `MAGNET GRAZE + SHOT` / `ESP PRE-VISIBILITY SNAP`):**
  - 1–2 frame snaps into `< 5 px` with zero overshoot or instant brake to near-zero on hitbox entry.
  - Fast manual flicks that graze past a target bone inside a magnet FOV band, execute a `< 100 ms` **J-hook velocity-vector reversal** back onto a bone, and fire (`shot_fired` muzzle/hitmarker transient sync).
  - Accelerating from calm onto a newly appearing peripheral target within `16–67 ms` of its first visible pixel, or `< 70 ms` post-kill off-axis auto-switches.
- **🟠 ORANGE (`PIXEL LOCK` / `LINEAR PATH` / `SKELETON BONE SCAN` / `SOFT LOCK` / `ESP AUTO-SWITCH`):**
  - Sustained sub-pixel locks on moving targets (including off-center `left_shoulder`, `right_shoulder`, `pelvis`, or `limb` locks) and discrete **shoulder-to-shoulder / joint hopping** (`SKELETON BONE SCAN`).
  - **Deadzone Soft-Lock (`STRAFE SYNC`):** Cross-correlates enemy left/right strafe reversals against camera-pan reversals to catch sticky-aim reacting in `<= 68 ms` (`0–4` frames vs. `170–250 ms` human visual reaction) even when a deadzone prevents `0 px` locks.
  - Robotic straight-line flicks (`linearity_ratio >= threshold`) and rapid post-engagement target-cycling (`<= 115 ms`).
- **🟡 YELLOW (`FAST ACQUISITION` / `SHORT LOCK`):** Borderline high-velocity flicks or brief locks surfaced for human contextual review.
- **Clip-Wide Legitbot Statistical Profile:** Aggregates all fast flicks across the clip (`graze_mean_px ± graze_std_px`, coefficient of variation `CV`, `relock_rate`, off-center bone dwell %, bone-switch count, median strafe lag, and a `0–100` Closet Suspicion Index).
- **Instant Zero-YOLO Re-Scoring:** Raw per-frame detections + keypoints cache in memory and `~/.clipguard/cache/`, allowing `Strict` / `Balanced` / `Lenient` presets, custom threshold sliders, and crosshair `X/Y` offsets to re-score a 5-minute clip in **~125 ms**.

### 3. Stream URL Fetcher, Pre-Download Gameplay Scanner & Playlist Queue
- **Built-In `yt-dlp` Downloader:** Paste or drag-and-drop **YouTube**, **Twitch Clips/VODs**, **Medal.tv**, or **Streamable** links directly into the top bar.
- **FPS-First Scan Sizing (`720p60` vs. `1080p60`):** Defaults to `720p60 (Fast Scan)`—strictly prioritizing `>= 50 FPS` streams matching YOLOv8's `640px` input width at ~2.5× smaller file size—with a `1080p60 (Precision)` option for distant micro-targets.
- **Pre-Download Storyboard Gameplay Scanner:** Inspects lightweight storyboard sheets (~`40 KB`) *before* downloading media to warn on non-gameplay talking-head/commentary videos and highlight clickable green **`GAMEPLAY`** thumbnails for long VODs.
- **Interactive Timeline Clip Trim:** Videos over `60s` auto-enable **draggable green `[ IN / OUT ]` handles** on the timeline with dimmed outside curtains, `Shift+drag` window sliding, a **Clip Length Recommendations** popup (`10s`, `15s`, `30s ★`, `45s`, `60s`, `Full`), and **[Save Subclip]**.
- **Pop-Out Clips Playlist:** Dedicated `clips/` library with automatic URL deduplication, Explorer launcher, and a non-modal scrollable **Playlist (`N`)** window displaying `16:9` thumbnails and cached Risk Score badges.

### 4. Embedded Streamable HTTP MCP Server (AI Agent Integration)
- Hosts a stateless **MCP v2** endpoint at `http://127.0.0.1:8765/mcp` inside the running GUI process (with port-pinned DNS-rebinding & Origin protection).
- Exposes **18 thread-safe tools** (including `get_legitbot_profile()`) via a Qt `QObject` signal bridge + lock-protected `TelemetrySnapshot` so VS Code / Copilot / Claude agents can load clips, scrub frames, run GPU analysis, inspect `get_event_window()` kinematic & bone traces, capture `2x`/`4x` zoomed inline PNG snapshots with wireframe skeletons, and mark verdicts live on screen.

---

## Installation Guide (Windows)

### 1. Clone & Create Virtual Environment (Python 3.11 or 3.12 + NVIDIA CUDA)
`requirements.txt` is pre-configured with the official PyTorch CUDA wheel index (`cu132`) and `onnxruntime-gpu` so NVIDIA RTX GPUs accelerate YOLOv8 + YOLOv8-Pose out of the box (with automatic CPU fallback on non-NVIDIA systems):

```powershell
git clone https://github.com/tehronin/ClipDetector.git
cd ClipDetector

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Enable Hardware-Accelerated `libmpv` Playback (`libmpv-2.dll`)
ClipGuard runs out of the box using its built-in OpenCV + `QPainter` playback engine, and automatically upgrades to hardware-accelerated **`libmpv`** when `libmpv-2.dll` is present:

1. Download the latest **`mpv-dev-x86_64-*.7z`** release from [zhongfly/mpv-winbuild](https://github.com/zhongfly/mpv-winbuild/releases) or [shinchiro/mpv-winbuild-cmake](https://sourceforge.net/projects/mpv-player-windows/files/libmpv/).
2. Extract **`libmpv-2.dll`** into the project root (next to `main.py`), `bin/`, or any folder on your Windows `PATH`.

*(Note: FFmpeg is bundled automatically via `imageio-ffmpeg` for `yt-dlp` 60 FPS stream merging, VOD slicing, and H.264 `.mp4` highlight exports.)*

### 3. Bundled YOLOv8 Detection & Pose Weights (`models/`)
Three pre-configured models are included in `models/` and auto-discovered on launch:
- `sunxds_0.2.1_640.pt` & `sunxds_0.2.1_nano_320.onnx` ([Weser87/yolov8_aimbot](https://github.com/Weser87/yolov8_aimbot/tree/main/models)):
  - `7: head` → **Head**
  - `0: player`, `1: bot`, `5: hideout_target_human` → **Enemy**
  - Non-target classes (`weapon`, `outline`, `dead_body`, `smoke`, `fire`) → **Ignore**
- `yolov8n-pose.pt` (Ultralytics 17-keypoint pose model): runs cropped-ROI skeleton joint inference on active targets for shoulder-to-shoulder, pelvis, and limb tracking.

You can load any custom `.pt` or `.onnx` YOLOv8 model at any time via **Model...** or remap classes and closet-cheat thresholds in **Settings**.

---

## Quick Start & Usage

### Launch ClipGuard
```powershell
.\.venv\Scripts\python.exe main.py
```

- **Instant Synthetic Demo:** Click **Demo** in the top action bar to generate and open a playable 15-second 60 FPS synthetic target-range clip showcasing both classic blatant anomalies (`HARD SNAP`, `ZERO-JERK STOP`, `PIXEL LOCK`, `LINEAR PATH`) and humanized closet-cheat detections (`MAGNET GRAZE + SHOT` and `BONE LOCK / SKELETON BONE SCAN`) with live 9-bone wireframe overlays.
- **Scan a YouTube / Twitch Clip:** Paste a link into **Stream URL**, choose `720p60 (Fast Scan)` or `1080p60 (Precision)`, click **Fetch Clip**, drag the green **`[  ]`** timeline handles to isolate a `15s–60s` fight if needed, and click **Analyze**.
- **Export Evidence:** Click **Export** to save a structured **JSON Forensic Report** (including `behavior_profile`) or render an **Annotated Highlight MP4** (`±1.5s` around active flags with burned-in boxes, 9-bone skeletons, aim trail, bone target vector, and telemetry HUD).

### Keyboard Shortcuts

| Shortcut | Action |
| :--- | :--- |
| `Space` | Play / Pause video |
| `Left` / `,` | Pause & step backward `1` frame |
| `Right` / `.` | Pause & step forward `1` frame |
| `[` | Set `A` loop marker at playhead |
| `]` | Set `B` loop marker at playhead & enable A-B Loop |
| `Shift + Drag` *(on timeline)* | Slide active `[ IN / OUT ]` clip trim window |
| `Up` / `Down` | Jump to previous / next flagged event (`t - 1.5s` @ `0.25x`) |

---

## VS Code / AI Agent MCP Setup

ClipGuard automatically starts its embedded MCP server at `http://127.0.0.1:8765/mcp` (click the green **`MCP: ON (8765)`** pill in the top bar to copy the URL, copy the config snippet, or toggle the server).

The included `.mcp.json` connects VS Code Copilot / MCP clients directly to the live app:

```json
{
  "mcpServers": {
    "clipguard": {
      "type": "http",
      "url": "http://127.0.0.1:8765/mcp"
    }
  }
}
```

**CLI Options & Verification Suites:**
```powershell
# Run built-in synthetic kinematic & multi-FPS invariance self-test
.\.venv\Scripts\python.exe main.py --self-test

# Run end-to-end Streamable HTTP MCP client, UI sync & security smoke suite
.\.venv\Scripts\python.exe tests\test_mcp_smoke.py

# Customize MCP port or disable MCP listener
.\.venv\Scripts\python.exe main.py --mcp-port 8765
.\.venv\Scripts\python.exe main.py --no-mcp
```

---

## Project Structure

```text
ClipDetector/
├── main.py                     # App entry point, Fusion dark stylesheet, CLI flags & exception hook
├── requirements.txt            # Python 3.11+ & CUDA 13.2 PyTorch / ONNX Runtime GPU dependencies
├── .mcp.json                   # VS Code Streamable HTTP MCP configuration
├── assets/
│   └── clipguard_gui.png       # Review-desk UI screenshot (with 9-bone skeleton & Closet Profile)
├── models/                     # Bundled YOLOv8 FPS weights (.pt/.onnx) + yolov8n-pose.pt
├── clips/                      # Downloaded YouTube/Twitch/Medal clips & sidecar metadata
├── app/
│   ├── config.py               # Persistent ~/.clipguard/config.json & Strict/Balanced/Lenient presets
│   ├── core/
│   │   ├── video_io.py         # Metadata probe, LRU frame reader, AnalysisWorker & SubclipSaveWorker
│   │   ├── detector.py         # CUDA YOLOv8 + YOLOv8-Pose 9-bone rig, shot detector & ByteTrack
│   │   ├── analyzer.py         # Multi-bone kinematics, closet-cheat statistical profiler & self-test
│   │   ├── downloader.py       # yt-dlp 720p60/1080p60 fetcher & pre-download storyboard scanner
│   │   └── exporter.py         # Forensic JSON report & OpenCV/FFmpeg H.264 highlight MP4 renderer
│   ├── mcp/
│   │   ├── bridge.py           # Thread-safe Qt QObject dispatcher & TelemetrySnapshot cache
│   │   └── server.py           # Embedded MCPServer v2 Streamable HTTP runner (18 tools)
│   └── ui/
│       ├── main_window.py      # 4-zone review desk, Closet Profile card, Clip Trim & MCP pill
│       ├── player_widget.py    # Embedded libmpv (ASS OSD) + QPainter skeleton & zoom surface
│       ├── playlist_window.py  # Pop-out Clips Playlist, Storyboard VOD slicer & Length Tips popup
│       ├── timeline_bar.py     # Interactive scrubber with draggable [IN/OUT] handles & flag ticks
│       ├── telemetry_graph.py  # Synchronized dual-axis PyQtGraph Velocity & Bone Distance panel
│       └── settings_dialog.py  # Kinematic & closet-cheat sliders, GPU/Pose toggles & calibration
└── tests/
    └── test_mcp_smoke.py       # Automated Streamable HTTP MCP smoke, busy-guard & security tests
```

