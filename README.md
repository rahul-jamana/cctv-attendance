# CCTV Face Recognition Attendance System (with Anti-Spoofing)

Real-time multi-face detection, recognition, and **anti-spoofing (no proxy attendance)** system using **InsightFace (`buffalo_sc`)**, **MiniFASNet ONNX Liveness (`MiniFASNetV2` + `MiniFASNetV1SE`)**, **ONNX Runtime** (auto-selecting `CUDAExecutionProvider` on GPU when available, or `CPUExecutionProvider`), and **OpenCV** — supporting laptop/USB webcams, browser webcams, and real office/classroom **LAN RTSP / Hikvision ISAPI CCTV** cameras.

---

## Components

- **Desktop OpenCV App (`attendance_system.py`)**
  - Live anti-spoof webcam & RTSP CCTV enrollment (15-frame averaged 512-D template saved to `embeddings.pkl`).
  - Simultaneous multi-face recognition with cosine similarity (`0.40` default) and consecutive-frame anti-flicker verification (`3` frames default).
  - Multi-scale MiniFASNet passive liveness checks (`0.45` default) that block mobile-phone screen replays and printed photos during both attendance and live enrollment.
  - Lag-free `ThreadedVideoStream` reader (drops stale RTSP buffer frames), `rtsp_transport;tcp` over FFmpeg, automatic stream reconnect, Hikvision HTTP/ISAPI snapshot fallback, auto-encoding of `@` in RTSP passwords, and RTSP credential masking in logs.
- **Web Dashboard (`web_app.py`) & Registration Page (`/register`)**
  - FastAPI browser interface with a main Attendance Dashboard (`/`) and a dedicated Face Registration page (`/register`), supporting browser camera (`getUserMedia`), async low-latency Python webcam / RTSP CCTV MJPEG streaming, and uploaded photo testing/enrollment.
  - Live controls for **Anti-Spoof Liveness** toggle, **Liveness Threshold** (`0.45` default), **Cosine Similarity Threshold** (`0.40` default), **Anti-Flicker Consecutive Frames** (`3` default), **Detection Size (`det_size`)** (`480` default in Web UI), **Camera / RTSP Source**, and **Hikvision CCTV Reboot** — persisted automatically to `settings.json`.
  - **Blocked Proxy / Spoof Attempts** audit log, **Spoofs Blocked** counter, enrolled profile management, session reset, and `attendance.csv` download.
  - One-click Windows launcher (`start_dashboard.bat`) that starts `web_app.py` and opens `http://127.0.0.1:8000`.
- **Automated Test Suite (`test_attendance.py`)**
  - 14 `unittest` test cases covering mobile/print proxy blocking (even at `1.00` cosine similarity), streak resets on spoof frames, simultaneous real + spoof multi-face frames, enrollment spoof rejection, RTSP credential masking & `@` encoding, Hikvision snapshot fallback, `ThreadedVideoStream` recovery, `settings.json` persistence, `det_size` / provider / reboot validation, `/register` routes, CLI argument parsing, and FastAPI/MJPEG endpoints.

---

## Setup & Installation

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

On first run, models are downloaded and cached automatically:
- **InsightFace `buffalo_sc`** (~15–30 MB: `det_500m.onnx` SCRFD detector + `w600k_mbf.onnx` MobileFaceNet 512-D recognizer) → `~/.insightface/models/buffalo_sc`
- **MiniFASNet Anti-Spoofing ONNX** (~3.5 MB total: `MiniFASNetV2.onnx` + `MiniFASNetV1SE.onnx`) → `~/.insightface/models/anti_spoof`

---

## How Anti-Spoofing (No Proxy Attendance) Works

1. Every detected face is evaluated by an ensemble of two CPU ONNX models:
   - `MiniFASNetV2.onnx` (`2.7x` expanded face crop)
   - `MiniFASNetV1SE.onnx` (`4.0x` expanded face crop)
2. Averaged softmax probabilities classify each detection into **Real**, **Screen/Replay** (mobile phone / tablet display), or **Photo/Print** (printed paper).
3. If `liveness_score < LIVENESS_THRESHOLD` (default `0.45`):
   - A red **`SPOOF (<type>)`** bounding box is rendered on screen.
   - That person's consecutive-frame streak (`consecutive_counts`) immediately resets to **`0`**.
   - **No row is written to `attendance.csv`**, even if the face embedding closely matches an enrolled user (`> 0.40`).
   - Live camera enrollment (`enroll_person` and `/api/enroll/frame` with `check_liveness=true`) also rejects spoof frames.
4. **Lighting Tip:** In real-world testing, spoof attacks scored `0.00–0.11` while dim laptop webcam frames occasionally bordered `0.50–0.55`, so the default threshold is tuned to **`0.45`**. You can adjust it anytime via `--liveness-threshold` or the Web UI slider.

---

## Option 1: Desktop OpenCV Mode (`attendance_system.py`)

### Run with Laptop Webcam (Default `0`)
```powershell
.\.venv\Scripts\python.exe attendance_system.py
```

### Run with Real Office / Classroom LAN CCTV (RTSP)
```powershell
.\.venv\Scripts\python.exe attendance_system.py --source "rtsp://USER:PASS@192.168.1.50:554/Streaming/Channels/101" --consecutive 2 --det-size 960
```

### Interactive Controls
1. On first run (when `embeddings.pkl` is empty), type a person's name and face the camera for **15 live frames** to save an averaged 512-D template.
2. Add more people sequentially or press **Enter** on a blank prompt to start **Attendance Mode**.
3. While running:
   - Press **`Q`** to quit.
   - Press **`R`** to switch back to Enrollment Mode.

### CLI Options
| Flag | Default | Description |
|---|---:|---|
| `--source` | `0` (`CAMERA_SOURCE` env) | Local webcam index (`0`, `1`, ...) or RTSP/video URL (`rtsp://...`) |
| `--threshold` | `0.40` | Minimum cosine similarity to match an enrolled profile |
| `--consecutive` | `3` | Consecutive live frames required before marking `attendance.csv` |
| `--liveness-threshold` | `0.45` | Minimum MiniFASNet real-face probability (`0.0–1.0`) |
| `--det-size` | `640` | Square SCRFD detection size (try `960` or `1280` for wider/distant CCTV) |
| `--disable-liveness` | `False` | Disable anti-spoofing check (debugging only — not recommended) |

### Environment Variables
| Variable | Default | Purpose |
|---|---|---|
| `CAMERA_SOURCE` | `0` | Default webcam index or RTSP URL when `--source` is omitted |
| `ANTI_SPOOF_MODELS_DIR` | `~/.insightface/models/anti_spoof` | Local directory for cached MiniFASNet ONNX files |
| `OPENCV_FFMPEG_CAPTURE_OPTIONS` | `rtsp_transport;tcp` | FFmpeg RTSP capture options set automatically for network streams |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address and port for `web_app.py` |

---

## Option 2: Web Dashboard Mode (`web_app.py`)

```powershell
.\.venv\Scripts\python.exe web_app.py
```
Or double-click **`start_dashboard.bat`** on Windows to launch the server and open the dashboard automatically.

Open `http://127.0.0.1:8000` in your browser (or `http://127.0.0.1:8000/register` for dedicated face registration):
- **Start Browser Camera** (`getUserMedia`) or **Use Python / CCTV Stream** (enter `0` or an `rtsp://...` URL, click **Set Source**, then start stream).
- **Test Photo** uploads a single image to check multi-face recognition and passive spoof blocking.
- **Enroll New Person** (on `/` or `/register`) captures **15 live frames** (liveness enforced) or **1 uploaded photo** (`check_liveness=false` for clean admin ID photos) and saves to `embeddings.pkl`.
- Tune **Anti-Spoof Liveness** toggle, **Liveness Threshold** (`0.45`), **Cosine Similarity Threshold** (`0.40`), **Anti-Flicker Consecutive Frames** (`3`), and **Detection Size (`det_size`)** (`480`). Settings persist in `settings.json`.
- Inspect **Blocked Proxy / Spoof Attempts**, trigger a **Hikvision CCTV Reboot**, reset session state, clear CSV, or download `attendance.csv`.

### REST API Endpoints
| Method & Path | Purpose |
|---|---|
| `GET /` | Main interactive HTML attendance dashboard |
| `GET /register` | Dedicated face registration HTML page |
| `GET /api/state` | Current enrolled names, attendance rows, settings, masked camera source, and recent spoofs |
| `POST /api/settings` | Update & persist `threshold`, `consecutive_required`, `liveness_enabled`, `liveness_threshold`, `det_size`, `camera_source` |
| `POST /api/camera/reboot` | Trigger an HTTP ISAPI reboot (`/ISAPI/System/reboot`) on the configured Hikvision camera |
| `POST /api/session/reset` | Clear in-memory `session_logged`, streaks, and spoof log (`?clear_csv=true` deletes CSV) |
| `DELETE /api/enrolled/{name}` | Remove an enrolled person from `embeddings.pkl` |
| `GET /api/attendance/csv` | Download `attendance.csv` |
| `POST /api/enroll/frame` | Process an enrollment frame (`name`, `file`, `target_frames`, `reset`, `check_liveness`) |
| `POST /api/enroll/cancel` | Discard buffered enrollment frames |
| `POST /api/attendance/frame` | Detect, verify liveness, match, and log attendance for one image frame |
| `GET /api/server_camera/stream` | Live async-annotated MJPEG stream from Python webcam or RTSP/HTTP CCTV (`mode`, `name`, `target_frames`, `source`) |
| `POST /api/server_camera/stop` | Stop the active Python/RTSP MJPEG stream |

---

## Real Office / Classroom LAN CCTV Requirements & Pre-Flight Test

### Hardware & Network Prerequisites
1. **IP Camera or NVR/DVR with RTSP Enabled** (port `554` reachable on the same LAN/VLAN; prefer **H.264** video codec over H.265 for OpenCV FFmpeg reliability).
2. **Common RTSP URL Formats:**
   - **Hikvision:** `rtsp://user:pass@IP:554/Streaming/Channels/101` (`102` = sub-stream)
   - **Dahua / CP Plus:** `rtsp://user:pass@IP:554/cam/realmonitor?channel=1&subtype=0` (`subtype=1` = sub-stream)
   - **TP-Link Tapo:** `rtsp://user:pass@IP:554/stream1` (`stream2` = sub-stream)
   - **Reolink:** `rtsp://user:pass@IP:554/h264Preview_01_main`
3. **Physical Placement:** Mount at **1.5–2.2 m height** at entrances/choke points facing approaching faces (avoid steep >30° downward ceiling angles and harsh backlighting). Keep faces **≥60–80 px** wide for reliable recognition and anti-spoofing.

### Quick Connectivity Check (Windows PowerShell)
```powershell
# 1. Verify TCP port 554 reaches your camera/NVR:
Test-NetConnection -ComputerName <CAMERA_IP> -Port 554

# 2. Verify OpenCV reads frames over RTSP TCP:
$env:OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp"
.\.venv\Scripts\python.exe -c "import cv2; cap=cv2.VideoCapture('rtsp://USER:PASS@IP:554/PATH', cv2.CAP_FFMPEG); print('Opened:', cap.isOpened()); ret, f=cap.read(); print('Frame:', ret, None if f is None else f.shape)"
```

---

## Classroom Capacity & CPU Benchmarks

Measured on standard laptop CPU (`CPUExecutionProvider`):
- **Multi-face detection (`buffalo_sc`):** ~`296 ms` for 18 faces (`--det-size 960`), ~`508–676 ms` for 32 simultaneous faces (`--det-size 640` / `960`).
- **MiniFASNet anti-spoofing:** ~`27.5 ms` per face.
- **Database lookup (`_find_best_match` across 500 students):** ~`12.1 ms` per face.

| Classroom Setup | Practical Capacity | Notes |
|---|---|---|
| **1 × 1080p CCTV on front wall** (seated students) | **10 – 15 students** | Back-row faces (>6–8 m away) drop below ~35 px and get occluded by front rows |
| **1 × 4K CCTV** (or **2 × 1080p**) w/ `--det-size 1280` | **25 – 35 students** | Requires clear line of sight (staggered/tiered seating) |
| **1 × 1080p CCTV at Classroom Doorway** *(Recommended)* | **60 – 120+ students** (up to **500 enrolled**) | Students enter 1–3 at a time with large frontal faces; use `--consecutive 2 --det-size 960` |

### Current Operational Scope & Future Scaling Notes
- **Session vs. Daily Deduplication:** `session_logged` deduplicates per running session in memory (restart or click **Reset Session** between lectures/days; for 24×7 unattended service, replace `session_logged` + CSV with SQLite/PostgreSQL date-keyed logging).
- **CPU vs. GPU Scaling:** `MODEL_PACK = "buffalo_sc"` is used for speed and low memory footprint, and `get_onnx_providers()` automatically uses `CUDAExecutionProvider` when `onnxruntime-gpu` + CUDA are available, falling back to `CPUExecutionProvider` on standard laptops. For >300–500 enrolled identities, upgrade `MODEL_PACK` to `buffalo_l` with GPU acceleration.
- **Security:** RTSP passwords are masked in console/API outputs (`mask_stream_credentials`), and `web_app.py` binds to `127.0.0.1:8000` by default. Add authentication and HTTPS reverse proxy before exposing `HOST=0.0.0.0` on a shared network.

---

## Running Tests & Verification

```powershell
# Run full automated unittest suite (14 tests):
.\.venv\Scripts\python.exe -m unittest test_attendance.py -v

# Lint check:
ruff check attendance_system.py web_app.py test_attendance.py
```

Verified real-model (`buffalo_sc` + `MiniFASNet`) scenarios:
- **Real person (`image_T1.jpg`):** Enrolled and marked after 3 consecutive frames (`liveness_score=1.0`, `score=1.0`), including under 55% dim lighting and downscaled (`320×426`) CCTV sizing.
- **Mobile/tablet replay (`image_F2.jpg`, same person at `0.5074` similarity):** Blocked across enrollment and 5 attendance frames (`Screen/Replay`, `liveness_score=0.0059`, `streak=0`, 0 CSV rows).
- **Printed photo (`image_F1.jpg`), phone-bezel spoof, tilted/blurred/zoomed screens:** All blocked (`liveness_score` `0.0000–0.1083`).
- **Simultaneous mixed frame (real + mobile spoof):** Live employee marked; spoof in the same frame blocked.
- **Mid-streak spoof reset (`2 live → 1 spoof → 3 live`):** Streak resets to `0` on the spoof frame and marks only after 3 uninterrupted live frames.

---

## Generated Files (Git-Ignored)

- `embeddings.pkl` — local dictionary mapping enrolled names to L2-normalized 512-D embeddings.
- `attendance.csv` — attendance log with columns `Name,Date,Time` (deduplicated per session).
- `settings.json` — persisted web dashboard settings (thresholds, `det_size`, and camera source).
