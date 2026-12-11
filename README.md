# CCTV Face Recognition Attendance System

Real-time multi-face detection, recognition, and **anti-spoofing (no proxy attendance)** system running on CPU using **InsightFace (`buffalo_sc`)**, **MiniFASNet ONNX Liveness (`MiniFASNetV2` + `MiniFASNetV1SE`)**, **ONNX Runtime (`CPUExecutionProvider`)**, and **OpenCV** (supporting both webcams and office LAN **RTSP CCTV** streams).

Includes both:
- **Desktop OpenCV App** (`attendance_system.py`) — standalone script with live anti-spoof webcam/RTSP enrollment, multi-face recognition, consecutive-frame anti-flicker verification, lag-free threaded RTSP reader with auto-reconnect, and `attendance.csv` logging.
- **Web Dashboard** (`web_app.py`) — FastAPI browser UI supporting browser webcam (`getUserMedia`), direct Python webcam / RTSP CCTV streaming, photo testing, anti-spoof liveness threshold & toggle, blocked proxy audit table, tunable similarity/anti-flicker sliders, and CSV export.
- **Automated Test Suite** (`test_attendance.py`) — `unittest` suite covering mobile-phone/print proxy blocking, streak resets, simultaneous real+spoof faces, RTSP reconnect/masking, and FastAPI endpoints.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

On first run, the app automatically downloads:
- InsightFace's `buffalo_sc` model pack (~15–30 MB) to `~/.insightface/models/buffalo_sc`
- MiniFASNet anti-spoofing ONNX weights (~3.5 MB total) to `~/.insightface/models/anti_spoof`

## Option 1: Desktop OpenCV Mode (Webcam or Office LAN CCTV)

```bash
# Default laptop webcam (index 0):
python attendance_system.py

# Real office LAN CCTV over RTSP (also supports CAMERA_SOURCE env var):
python attendance_system.py --source "rtsp://user:pass@192.168.1.50:554/Streaming/Channels/101" --det-size 960
```

1. On first run (when `embeddings.pkl` does not exist), enter a person's name and look at the camera for 15 live frames to generate an averaged 512-D face template (spoof/photo frames are automatically blocked).
2. Add more people sequentially or press **Enter** on a blank prompt to start **Attendance Mode**.
3. Controls:
   - Press **`Q`** to quit.
   - Press **`R`** to switch back to Enrollment Mode.

## Option 2: Web Dashboard Mode

```bash
python web_app.py
```

Open `http://127.0.0.1:8000` in your browser:
- **Start Browser Camera** or **Use Python / CCTV Stream** (enter `0` or an `rtsp://...` URL and click **Set Source**), or **Test Photo** for image uploads.
- **Anti-Spoof Liveness** (enabled by default, threshold `0.55`) blocks mobile-phone photos and printed photos from marking proxy attendance and logs them under **Blocked Proxy / Spoof Attempts**.
- **Enroll New Person** captures 15 live frames (with liveness check) or 1 uploaded photo and saves to `embeddings.pkl`.
- Tune **Liveness Threshold**, **Cosine Similarity Threshold** (`0.40`), and **Anti-Flicker Consecutive Frames** (`3`), reset session state, or download `attendance.csv`.

## Running Tests

```bash
python -m unittest test_attendance.py -v
```

## Generated Files (Git-Ignored)

- `embeddings.pkl` — local dictionary mapping enrolled names to L2-normalized 512-D embeddings.
- `attendance.csv` — attendance log with columns `Name,Date,Time` (deduplicated per session).
