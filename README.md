# CCTV Face Recognition Attendance System

Real-time multi-face detection and recognition attendance system running on a standard laptop CPU using **InsightFace (`buffalo_sc`)**, **ONNX Runtime (`CPUExecutionProvider`)**, and **OpenCV**.

Includes both:
- **Desktop OpenCV App** (`attendance_system.py`) — standalone single-file script with webcam enrollment, multi-face recognition, 3-frame anti-flicker verification, and `attendance.csv` logging.
- **Web Dashboard** (`web_app.py`) — FastAPI browser UI supporting browser webcam (`getUserMedia`), direct Python webcam streaming (`cv2.VideoCapture(0)`), photo testing, tunable threshold/anti-flicker sliders, and CSV export.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

The first run automatically downloads InsightFace's `buffalo_sc` model pack (~15–30 MB) to `~/.insightface/models/buffalo_sc`.

## Option 1: Desktop OpenCV Mode

```bash
python attendance_system.py
```

1. On first run (when `embeddings.pkl` does not exist), enter a person's name and look at the webcam for 15 frames to generate an averaged 512-D face template.
2. Add more people sequentially or press **Enter** on a blank prompt to start **Attendance Mode**.
3. Controls:
   - Press **`Q`** to quit.
   - Press **`R`** to switch back to Enrollment Mode.

## Option 2: Web Dashboard Mode

```bash
python web_app.py
```

Open `http://127.0.0.1:8000` in your browser:
- **Start Browser Camera** (recommended) or **Use Laptop Camera (Python)** for live recognition, or **Test Photo** for image uploads.
- **Enroll New Person** captures 15 live frames (or 1 uploaded photo) and saves to `embeddings.pkl`.
- Tune the **Cosine Similarity Threshold** (default `0.40`) and **Anti-Flicker Consecutive Frames** (default `3`), view live `attendance.csv` rows, reset session state, or download `attendance.csv`.

## Generated Files (Git-Ignored)

- `embeddings.pkl` — local dictionary mapping enrolled names to L2-normalized 512-D embeddings.
- `attendance.csv` — attendance log with columns `Name,Date,Time` (deduplicated per session).
