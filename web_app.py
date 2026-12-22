"""Web dashboard for the InsightFace (buffalo_sc) face recognition attendance system.

Provides an easy-to-test browser UI on top of the core helpers in
``attendance_system.py`` supporting:
- Browser webcam (``getUserMedia``) with real-time canvas bounding boxes
- Direct Python webcam or RTSP CCTV stream (lag-free MJPEG stream)
- Passive MiniFASNet anti-spoofing (blocks mobile-phone / printed photo proxies)
- Photo upload testing for multi-face recognition, spoof testing, or enrollment
- Live enrollment progress, tunable thresholds, spoof audit log, and CSV export

Run locally with:
    .venv\\Scripts\\python.exe web_app.py
Then open http://127.0.0.1:8000 in your browser.
"""

from __future__ import annotations

import csv
import hashlib
import hmac
import io
import os
import re
import threading
import time
import traceback
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Annotated

import cv2
import numpy as np
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import (
    HTMLResponse,
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from pydantic import BaseModel, Field

import attendance_system as core


class SettingsPayload(BaseModel):
    """Runtime threshold, anti-flicker, liveness, and camera settings."""

    threshold: float = Field(default=core.SIMILARITY_THRESHOLD, ge=0.10, le=0.90)
    consecutive_required: int = Field(
        default=core.CONSECUTIVE_FRAMES_REQUIRED, ge=1, le=10
    )
    liveness_enabled: bool = Field(default=core.LIVENESS_ENABLED)
    liveness_threshold: float = Field(default=core.LIVENESS_THRESHOLD, ge=0.10, le=0.95)
    det_size: int = Field(default=640, ge=320, le=1280)
    camera_source: str | None = Field(default=None)
    google_sheets_url: str | None = Field(default=None)


class GoogleSheetsSyncPayload(BaseModel):
    """Payload for configuring and syncing Google Sheets."""

    google_sheets_url: str | None = Field(default=None)


class CameraCreatePayload(BaseModel):
    """Payload for adding a classroom/zone camera to the multi-camera grid."""

    name: str = Field(..., min_length=1, max_length=60)
    source: str = Field(..., min_length=1)


class TeacherControlPayload(BaseModel):
    """Payload for starting or stopping a timed teacher classroom scan."""

    cam_id: str = Field(..., min_length=1)
    duration_seconds: int = Field(default=300, ge=30, le=3600)


class PinLoginPayload(BaseModel):
    """Payload for unlocking the temporary site PIN."""

    pin: str = Field(..., min_length=1, max_length=32)


SITE_PIN = os.environ.get("CCTV_SITE_PIN", "2005").strip()
PIN_COOKIE_NAME = "cctv_pin_auth"
_PIN_SECRET = os.environ.get("CCTV_PIN_SECRET", "cctv-testing-pin-salt-2005")


def _expected_pin_cookie(pin: str) -> str:
    """Return deterministic HMAC token for the active site PIN."""
    return hmac.new(
        _PIN_SECRET.encode("utf-8"),
        pin.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class AttendanceWebState:
    """Thread-safe shared state for the web attendance session."""

    def __init__(
        self,
        embeddings_path: str = core.EMBEDDINGS_FILE,
        attendance_path: str = core.ATTENDANCE_FILE,
        settings_path: str | None = None,
    ) -> None:
        self.lock = threading.Lock()
        self.lock = threading.RLock()
        self.infer_lock = threading.Lock()
        self.face_app = None
        self.enroll_face_app = None
        self.liveness_detector = None
        self.embeddings_path = embeddings_path
        self.attendance_path = attendance_path
        if settings_path is not None:
            self.settings_path: str | None = settings_path
        elif embeddings_path == core.EMBEDDINGS_FILE:
            self.settings_path = core.SETTINGS_FILE
        else:
            self.settings_path = None
        if embeddings_path == core.EMBEDDINGS_FILE:
            self.students_db_path = core.STUDENTS_DB_FILE
            self.student_faces_dir = core.STUDENT_FACES_DIR
        else:
            base_dir = os.path.dirname(embeddings_path) or "."
            self.students_db_path = os.path.join(base_dir, "students_db.json")
            self.student_faces_dir = os.path.join(base_dir, "student_faces")

        saved = core.load_settings(self.settings_path) if self.settings_path else {}
        self.threshold = float(saved.get("threshold", core.SIMILARITY_THRESHOLD))
        self.consecutive_required = int(
            saved.get("consecutive_required", core.CONSECUTIVE_FRAMES_REQUIRED)
        )
        self.liveness_enabled = bool(
            saved.get("liveness_enabled", core.LIVENESS_ENABLED)
        )
        self.liveness_threshold = float(
            saved.get("liveness_threshold", core.LIVENESS_THRESHOLD)
        )
        self.det_size = int(saved.get("det_size", 640))
        if core.CAMERA_SOURCE_ENV:
            self.camera_source: int | str = core.CAMERA_SOURCE
        elif "camera_source" in saved:
            self.camera_source = core.parse_camera_source(str(saved["camera_source"]))
        else:
            self.camera_source = core.CAMERA_SOURCE

        self.session_logged: set[str] = set()
        self.consecutive_counts: dict[str, int] = {}
        self.enroll_buffers: dict[str, list[np.ndarray]] = {}
        self.enroll_best_frames: dict[str, tuple[float, np.ndarray, list[int]]] = {}
        self.spoof_events: list[dict[str, object]] = []
        self.spoof_blocked_count = 0
        self.live_detections: list[dict[str, object]] = []
        self.live_det_ts: float = 0.0
        self.server_cam_stop = threading.Event()
        self.server_cam_active = False
        raw_cams = saved.get("cameras", [])
        self.cameras: list[dict[str, str]] = (
            [
                {
                    "id": str(c.get("id") or uuid.uuid4().hex[:8]),
                    "name": str(c.get("name") or "Camera"),
                    "source": str(core.parse_camera_source(str(c.get("source") or "0"))),
                }
                for c in raw_cams
                if isinstance(c, dict) and str(c.get("source") or "").strip()
            ]
            if isinstance(raw_cams, list)
            else []
        )
        self.multi_cam_stops: dict[str, threading.Event] = {}
        self.multi_cam_counts: dict[str, dict[str, int]] = {}
        self.teacher_sessions: dict[str, dict[str, object]] = {}
        self.google_sheets_url: str = str(
            saved.get("google_sheets_url") or core.GOOGLE_SHEETS_URL_ENV
        ).strip()

    def persist_settings(self) -> None:
        """Save current settings to ``settings.json`` when configured."""
        if not self.settings_path:
            return
        core.save_settings(
            {
                "threshold": round(self.threshold, 2),
                "consecutive_required": self.consecutive_required,
                "liveness_enabled": self.liveness_enabled,
                "liveness_threshold": round(self.liveness_threshold, 2),
                "det_size": self.det_size,
                "camera_source": str(self.camera_source),
                "cameras": self.cameras,
                "google_sheets_url": self.google_sheets_url,
            },
            self.settings_path,
        )

    def get_face_app(self):
        """Lazily initialize InsightFace once so tests and server share it."""
        with self.lock:
            if self.face_app is None:
                self.face_app = core.create_face_app(
                    det_size=(self.det_size, self.det_size)
                )
            return self.face_app

    def get_enroll_face_app(self):
        """Return a fast 480px FaceAnalysis for mobile/webcam registration."""
        with self.lock:
            # Preserve test stubs injected via ``state.face_app = fake_app``.
            if self.face_app is not None and not hasattr(self.face_app, "prepare"):
                return self.face_app
            if self.enroll_face_app is None:
                self.enroll_face_app = core.create_face_app(det_size=(480, 480))
            return self.enroll_face_app

    def get_liveness_detector(self):
        """Lazily initialize MiniFASNet anti-spoofing once per process."""
        with self.lock:
            if self.liveness_detector is None:
                self.liveness_detector = core.create_liveness_detector()
            return self.liveness_detector


state = AttendanceWebState()


def _read_attendance_rows(filepath: str) -> list[dict[str, str]]:
    """Read logged attendance entries from ``attendance.csv``."""
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        return []
    rows: list[dict[str, str]] = []
    with open(filepath, mode="r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("Name") or "").strip()
            date = (row.get("Date") or "").strip()
            timestamp = (row.get("Time") or "").strip()
            if name:
                rows.append({"name": name, "date": date, "time": timestamp})
    return list(reversed(rows))


def _decode_uploaded_image(raw_bytes: bytes) -> np.ndarray:
    """Decode an uploaded JPEG/PNG image buffer into an OpenCV BGR array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="Invalid image file.")
    return frame


def _record_spoof_events(events: list[dict[str, object]]) -> None:
    """Append newly blocked proxy attempts (caller must hold ``state.lock``)."""
    if not events:
        return
    state.spoof_blocked_count += len(events)
    state.spoof_events.extend(events)
    if len(state.spoof_events) > 50:
        state.spoof_events = state.spoof_events[-50:]


def _record_live_detections(detections: list[dict[str, object]]) -> None:
    """Store latest frame detections for the side panel (caller holds ``state.lock``)."""
    state.live_detections = [
        {
            "name": str(det.get("name", "Unknown")),
            "score": float(det.get("score", 0.0)),
            "streak": int(det.get("streak", 0)),
            "marked": bool(det.get("marked", False)),
            "is_real": bool(det.get("is_real", True)),
            "spoof": bool(det.get("spoof", False)),
            "liveness_score": float(det.get("liveness_score", 1.0)),
            "spoof_type": str(det.get("spoof_type", "Real")),
        }
        for det in detections
    ]
    state.live_det_ts = time.monotonic()


def _snapshot_state() -> dict[str, object]:
    """Return a JSON-serializable snapshot of enrolled DB and session log."""
    _, ctx_id = core.get_execution_providers()
    with state.lock:
        db = core.load_embeddings(state.embeddings_path)
        return {
            "enrolled": sorted(db.keys()),
            "session_logged": sorted(state.session_logged),
            "attendance_rows": _read_attendance_rows(state.attendance_path),
            "threshold": round(state.threshold, 2),
            "consecutive_required": state.consecutive_required,
            "liveness_enabled": state.liveness_enabled,
            "liveness_threshold": round(state.liveness_threshold, 2),
            "det_size": state.det_size,
            "device": "GPU (CUDA)" if ctx_id == 0 else "CPU",
            "camera_source": core.mask_stream_credentials(state.camera_source),
            "spoof_blocked_count": state.spoof_blocked_count,
            "recent_spoofs": list(reversed(state.spoof_events[-10:])),
            "model_pack": core.MODEL_PACK,
            "server_camera_active": state.server_cam_active,
            "google_sheets_url": state.google_sheets_url,
            "live_detections": (
                list(state.live_detections)
                if (time.monotonic() - state.live_det_ts) <= 2.5
                else []
            ),
        }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Preload buffalo_sc and MiniFASNet on CPU when the web server starts."""
    state.get_face_app()
    state.get_liveness_detector()
    yield
    state.server_cam_stop.set()
    for stop_ev in list(state.multi_cam_stops.values()):
        stop_ev.set()
    for sess in list(state.teacher_sessions.values()):
        ev = sess.get("stop_event")
        if isinstance(ev, threading.Event):
            ev.set()


app = FastAPI(title="Face Recognition Attendance Web App", lifespan=lifespan)

PIN_LOCK_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Access PIN Required</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 20px;
      background: #f5f5f5;
      color: #111111;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    }
    .card {
      width: 100%;
      max-width: 380px;
      background: #ffffff;
      border: 1px solid #d4d4d4;
      border-radius: 10px;
      padding: 26px 22px;
      box-shadow: 0 6px 24px rgba(0, 0, 0, 0.06);
      text-align: center;
    }
    h1 {
      margin: 0 0 8px;
      font-size: 20px;
      font-weight: 700;
    }
    p {
      margin: 0 0 18px;
      font-size: 13px;
      color: #555555;
      line-height: 1.45;
    }
    input {
      width: 100%;
      padding: 12px 14px;
      font-size: 20px;
      letter-spacing: 6px;
      text-align: center;
      border: 1px solid #222222;
      border-radius: 8px;
      outline: none;
      background: #ffffff;
      color: #111111;
      margin-bottom: 12px;
    }
    button {
      width: 100%;
      padding: 12px 16px;
      font-size: 15px;
      font-weight: 600;
      border: none;
      border-radius: 8px;
      background: #111111;
      color: #ffffff;
      cursor: pointer;
    }
    button:disabled {
      opacity: 0.6;
      cursor: not-allowed;
    }
    .err {
      min-height: 18px;
      margin-top: 10px;
      font-size: 13px;
      color: #b91c1c;
      font-weight: 600;
    }
  </style>
</head>
<body>
  <div class="card">
    <h1>Website Locked (Testing)</h1>
    <p>Enter the 4-digit access PIN to open the portal.</p>
    <form id="pinForm">
      <input id="pinInput" type="password" inputmode="numeric" autocomplete="one-time-code" maxlength="12" placeholder="••••" autofocus required />
      <button id="unlockBtn" type="submit">Unlock Website</button>
    </form>
    <div id="errBox" class="err"></div>
  </div>
  <script>
    const form = document.getElementById("pinForm");
    const input = document.getElementById("pinInput");
    const btn = document.getElementById("unlockBtn");
    const errBox = document.getElementById("errBox");
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      errBox.textContent = "";
      btn.disabled = true;
      try {
        const res = await fetch("/api/pin-login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ pin: input.value.trim() })
        });
        if (res.ok) {
          window.location.reload();
          return;
        }
        const data = await res.json().catch(() => ({}));
        errBox.textContent = data.detail || "Invalid PIN. Please try again.";
        input.select();
      } catch (_err) {
        errBox.textContent = "Network error. Please try again.";
      } finally {
        btn.disabled = false;
      }
    });
  </script>
</body>
</html>
"""


@app.middleware("http")
async def require_site_pin(request: Request, call_next):
    """Require the temporary testing PIN cookie before accessing pages or APIs."""
    pin = (SITE_PIN or "").strip()
    if not pin:
        return await call_next(request)

    path = request.url.path
    if path in {"/api/pin-login", "/api/pin-logout"}:
        return await call_next(request)

    cookie_val = request.cookies.get(PIN_COOKIE_NAME, "")
    expected = _expected_pin_cookie(pin)
    if cookie_val and hmac.compare_digest(cookie_val, expected):
        return await call_next(request)

    if path.startswith("/api/"):
        return JSONResponse({"detail": "PIN required"}, status_code=401)
    return HTMLResponse(content=PIN_LOCK_HTML, status_code=401)


@app.post("/api/pin-login")
def pin_login(payload: PinLoginPayload) -> Response:
    """Verify the site PIN and set an HttpOnly session cookie."""
    pin = (SITE_PIN or "").strip()
    if not pin:
        return JSONResponse({"ok": True})
    if not hmac.compare_digest(payload.pin.strip(), pin):
        raise HTTPException(status_code=401, detail="Invalid PIN")
    resp = JSONResponse({"ok": True})
    resp.set_cookie(
        key=PIN_COOKIE_NAME,
        value=_expected_pin_cookie(pin),
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 7,
        path="/",
    )
    return resp


@app.post("/api/pin-logout")
def pin_logout() -> Response:
    """Clear the site PIN cookie."""
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(key=PIN_COOKIE_NAME, path="/")
    return resp


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the live attendance monitoring web UI."""
    return HTMLResponse(content=WEB_UI_HTML)


@app.get("/register", response_class=HTMLResponse)
def register_page() -> HTMLResponse:
    """Serve the dedicated face registration web UI."""
    return HTMLResponse(content=REGISTER_UI_HTML)


@app.get("/multi", response_class=HTMLResponse)
def multi_camera_page() -> HTMLResponse:
    """Serve the Hikvision-style multi-camera grid monitoring UI."""
    return HTMLResponse(content=MULTI_UI_HTML)


@app.get("/teacher-dashboard", response_class=HTMLResponse)
def teacher_dashboard_page() -> HTMLResponse:
    """Serve the simplified Teacher Attendance Dashboard (no CCTV video)."""
    return HTMLResponse(content=TEACHER_UI_HTML)


@app.get("/students", response_class=HTMLResponse)
def students_directory_page() -> HTMLResponse:
    """Serve the Student Profiles & Face Directory Dashboard."""
    return HTMLResponse(content=STUDENTS_UI_HTML)


@app.get("/student-register", response_class=HTMLResponse)
def student_only_register_page() -> HTMLResponse:
    """Serve the standalone white/black mobile-friendly student registration form."""
    return HTMLResponse(content=STUDENT_REGISTER_UI_HTML)


def _delete_student_metadata(clean_name: str) -> None:
    """Remove student metadata and face photo (caller holds ``state.lock``)."""
    sdb = core.load_students_db(state.students_db_path)
    rec = sdb.pop(clean_name, None)
    if rec is not None:
        core.save_students_db(sdb, state.students_db_path)
        photo_file = str(rec.get("photo_file") or "").strip()
        if photo_file:
            p = os.path.join(state.student_faces_dir, os.path.basename(photo_file))
            if os.path.exists(p):
                os.remove(p)


def _upsert_student_record(
    clean_name: str,
    roll_number: str,
    dob: str,
    hostel_name: str,
    branch: str,
    course: str,
    angles_captured: str,
    frame: np.ndarray,
    bbox: list[int] | None,
) -> dict[str, object]:
    """Save student portrait and metadata (caller holds ``state.lock``)."""
    photo_file = core.save_student_face_image(
        clean_name, frame, bbox=bbox, faces_dir=state.student_faces_dir
    )
    sdb = core.load_students_db(state.students_db_path)
    prev = sdb.get(clean_name, {})
    record: dict[str, object] = {
        "id": clean_name,
        "name": clean_name,
        "roll_number": roll_number.strip() or str(prev.get("roll_number") or ""),
        "dob": dob.strip() or str(prev.get("dob") or ""),
        "hostel_name": hostel_name.strip() or str(prev.get("hostel_name") or ""),
        "branch": branch.strip() or str(prev.get("branch") or ""),
        "course": course.strip() or str(prev.get("course") or ""),
        "angles_captured": angles_captured.strip()
        or str(prev.get("angles_captured") or "Multi-Angle"),
        "photo_file": photo_file,
        "registered_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    sdb[clean_name] = record
    core.save_students_db(sdb, state.students_db_path)
    return record


def _list_merged_students() -> list[dict[str, object]]:
    with state.lock:
        emb_db = core.load_embeddings(state.embeddings_path)
        sdb = core.load_students_db(state.students_db_path)
        all_keys = sorted(set(emb_db.keys()) | set(sdb.keys()))
        students: list[dict[str, object]] = []
        for key in all_keys:
            rec = sdb.get(key, {})
            photo_file = str(rec.get("photo_file") or "")
            has_photo = bool(
                photo_file
                and os.path.exists(
                    os.path.join(state.student_faces_dir, os.path.basename(photo_file))
                )
            )
            students.append(
                {
                    "id": key,
                    "name": str(rec.get("name") or key),
                    "roll_number": str(rec.get("roll_number") or "—"),
                    "dob": str(rec.get("dob") or "—"),
                    "hostel_name": str(rec.get("hostel_name") or "—"),
                    "branch": str(rec.get("branch") or "—"),
                    "course": str(rec.get("course") or "—"),
                    "angles_captured": str(rec.get("angles_captured") or "Standard"),
                    "registered_at": str(rec.get("registered_at") or "—"),
                    "has_photo": has_photo,
                    "has_embedding": key in emb_db,
                }
            )
        return students


@app.get("/api/students")
def list_students() -> dict[str, object]:
    """Return all registered students, metadata, and directory summary counts."""
    students = _list_merged_students()
    branches = sorted({str(s["branch"]) for s in students if s["branch"] != "—"})
    courses = sorted({str(s["course"]) for s in students if s["course"] != "—"})
    hostels = sorted(
        {str(s["hostel_name"]) for s in students if s["hostel_name"] != "—"}
    )
    return {
        "students": students,
        "summary": {
            "total": len(students),
            "branches": branches,
            "courses": courses,
            "hostels": hostels,
        },
    }


@app.get("/api/students/export")
def export_students_csv() -> PlainTextResponse:
    """Export student directory metadata to ``students.csv``."""
    students = _list_merged_students()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "Name",
            "Roll Number",
            "Date of Birth",
            "Hostel",
            "Branch",
            "Course",
            "Angles",
            "Registered At",
        ]
    )
    for s in students:
        writer.writerow(
            [
                s["name"],
                s["roll_number"],
                s["dob"],
                s["hostel_name"],
                s["branch"],
                s["course"],
                s["angles_captured"],
                s["registered_at"],
            ]
        )
    return PlainTextResponse(
        content=buf.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="students.csv"'},
    )


@app.get("/api/students/{student_id}/photo")
def get_student_photo(student_id: str) -> Response:
    """Serve the stored face portrait JPEG for ``student_id``."""
    with state.lock:
        sdb = core.load_students_db(state.students_db_path)
        rec = sdb.get(student_id, {})
        photo_file = str(rec.get("photo_file") or "")
        if not photo_file:
            candidate = f"{core.safe_student_slug(student_id)}.jpg"
            photo_path = os.path.join(state.student_faces_dir, candidate)
        else:
            photo_path = os.path.join(
                state.student_faces_dir, os.path.basename(photo_file)
            )
    if not os.path.exists(photo_path):
        raise HTTPException(status_code=404, detail="Student photo not found.")
    with open(photo_path, "rb") as f:
        return Response(
            content=f.read(),
            media_type="image/jpeg",
            headers={"Cache-Control": "public, max-age=3600"},
        )


def _sync_student_async(student_rec: dict[str, object]) -> None:
    """Push a newly registered student record to Google Sheets in background."""
    url = state.google_sheets_url.strip()
    if not url:
        return
    payload = {"type": "student", **student_rec}
    threading.Thread(
        target=core.post_to_google_sheet,
        args=(url, payload),
        daemon=True,
    ).start()


def _sync_attendance_async(names: list[str], camera_label: str = "CCTV") -> None:
    """Push newly marked attendance rows to Google Sheets in background."""
    url = state.google_sheets_url.strip()
    if not url or not names:
        return
    sdb = core.load_students_db(state.students_db_path)
    date_str = time.strftime("%Y-%m-%d")
    time_str = time.strftime("%H:%M:%S")
    for person_name in names:
        rec = sdb.get(person_name, {})
        payload: dict[str, object] = {
            "type": "attendance",
            "name": person_name,
            "roll_number": str(rec.get("roll_number") or ""),
            "branch": str(rec.get("branch") or ""),
            "course": str(rec.get("course") or ""),
            "hostel_name": str(rec.get("hostel_name") or ""),
            "date": date_str,
            "time": time_str,
            "camera": camera_label,
        }
        threading.Thread(
            target=core.post_to_google_sheet,
            args=(url, payload),
            daemon=True,
        ).start()


@app.post("/api/google_sheets/sync_all")
def sync_all_to_google_sheets(
    payload: GoogleSheetsSyncPayload | None = None,
) -> dict[str, object]:
    """Save optional webhook URL and push all students + attendance to Google Sheets."""
    with state.lock:
        if payload is not None and payload.google_sheets_url is not None:
            state.google_sheets_url = payload.google_sheets_url.strip()
            state.persist_settings()
        url = state.google_sheets_url.strip()
        if not url:
            raise HTTPException(
                status_code=400,
                detail="Please enter your Google Apps Script Web App URL first.",
            )
        sdb = core.load_students_db(state.students_db_path)
        att_rows = _read_attendance_rows(state.attendance_path)

    students = _list_merged_students()
    enriched_att = []
    for row in att_rows:
        nm = str(row.get("name") or "")
        rec = sdb.get(nm, {})
        enriched_att.append(
            {
                "name": nm,
                "roll_number": str(rec.get("roll_number") or ""),
                "branch": str(rec.get("branch") or ""),
                "course": str(rec.get("course") or ""),
                "hostel_name": str(rec.get("hostel_name") or ""),
                "date": str(row.get("date") or ""),
                "time": str(row.get("time") or ""),
                "camera": "CCTV",
            }
        )
    ok, msg = core.post_to_google_sheet(
        url,
        {"type": "sync_all", "students": students, "attendance": enriched_att},
        timeout=12.0,
    )
    if not ok:
        raise HTTPException(status_code=502, detail=f"Google Sheets sync failed: {msg}")
    return {
        "status": "synced",
        "students_count": len(students),
        "attendance_count": len(enriched_att),
        "message": f"Synced {len(students)} student(s) and {len(enriched_att)} attendance row(s) to Google Sheets.",
    }


def _classroom_label(cam_name: str, index: int) -> str:
    """Map camera names like ``D8 - Camera 01`` to ``Classroom 8``."""
    match = re.match(r"^\s*D(\d+)\b", cam_name.strip(), re.IGNORECASE)
    if match:
        return f"Classroom {match.group(1)}"
    return f"Classroom {index + 1}"


def _teacher_state_snapshot() -> dict[str, object]:
    now = time.monotonic()
    with state.lock:
        db = core.load_embeddings(state.embeddings_path)
        classrooms: list[dict[str, object]] = []
        for idx, cam in enumerate(state.cameras):
            cid = cam["id"]
            sess = state.teacher_sessions.get(cid)
            active = bool(sess and sess.get("active"))
            ends_at = float(sess.get("ends_at", 0.0)) if sess else 0.0
            remaining = max(0, int(ends_at - now)) if active else 0
            classrooms.append(
                {
                    "id": cid,
                    "classroom": _classroom_label(cam["name"], idx),
                    "camera_name": cam["name"],
                    "active": active,
                    "remaining_seconds": remaining,
                    "marked_students": list(sess.get("marked_students", []))
                    if sess
                    else [],
                    "error": sess.get("error") if sess else None,
                }
            )
        return {
            "enrolled_count": len(db),
            "classrooms": classrooms,
        }


def _run_teacher_attendance_worker(
    cam_id: str,
    source: str,
    duration_seconds: int,
    stop_event: threading.Event,
) -> None:
    """Scan one classroom camera in the background for ``duration_seconds``."""
    face_app = state.get_face_app()
    liveness_detector = (
        state.get_liveness_detector() if state.liveness_enabled else None
    )
    try:
        stream = core.ThreadedVideoStream(source, opener=core._open_webcam)
    except RuntimeError as exc:
        with state.lock:
            sess = state.teacher_sessions.get(cam_id)
            if sess is not None:
                sess["active"] = False
                sess["error"] = str(exc)
        return

    counts_local: dict[str, int] = {}
    ends_at = time.monotonic() + float(duration_seconds)
    try:
        while not stop_event.is_set() and time.monotonic() < ends_at:
            ret, frame = stream.read(timeout=1.0)
            if not ret or frame is None:
                time.sleep(0.05)
                continue

            with state.lock:
                db = core.load_embeddings(state.embeddings_path)
                threshold = state.threshold
                req_streak = state.consecutive_required
                liv_enabled = state.liveness_enabled
                liv_thresh = state.liveness_threshold
                att_path = state.attendance_path
                det_sz = state.det_size
                live_det = (
                    (liveness_detector or state.get_liveness_detector())
                    if liv_enabled
                    else None
                )
                logged_copy = set(state.session_logged)

            if not db:
                time.sleep(0.5)
                continue

            max_infer_width = max(960, int(det_sz))
            infer_frame = frame
            if frame.shape[1] > max_infer_width:
                scale_back = float(frame.shape[1]) / float(max_infer_width)
                infer_frame = cv2.resize(
                    frame,
                    (max_infer_width, max(1, int(frame.shape[0] / scale_back))),
                )

            new_spoofs: list[dict[str, object]] = []
            with state.infer_lock:
                dets, newly_marked = core.process_attendance_frame(
                    frame=infer_frame,
                    face_app=face_app,
                    db=db,
                    consecutive_counts=counts_local,
                    session_logged=logged_copy,
                    threshold=threshold,
                    consecutive_required=req_streak,
                    attendance_path=att_path,
                    liveness_detector=live_det,
                    liveness_threshold=liv_thresh,
                    require_liveness=liv_enabled,
                    spoof_events=new_spoofs,
                )

            now_str = time.strftime("%H:%M:%S")
            with state.lock:
                state.session_logged.update(newly_marked)
                _record_spoof_events(new_spoofs)
                _record_live_detections(dets)
                if newly_marked:
                    _sync_attendance_async(newly_marked, camera_label=f"Classroom ({cam_id})")
                sess = state.teacher_sessions.get(cam_id)
                if sess is not None:
                    marked_list = sess.setdefault("marked_students", [])
                    if isinstance(marked_list, list):
                        seen = {
                            str(item.get("name"))
                            for item in marked_list
                            if isinstance(item, dict)
                        }
                        # Include anyone recognized in this class (newly marked or already in session)
                        for d in dets:
                            nm = str(d.get("name", ""))
                            if (
                                d.get("marked")
                                and nm
                                and not nm.startswith("Unknown")
                                and nm not in seen
                            ):
                                marked_list.append({"name": nm, "time": now_str})
                                seen.add(nm)
            time.sleep(0.2)
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        with state.lock:
            sess = state.teacher_sessions.get(cam_id)
            if sess is not None and sess.get("stop_event") is stop_event:
                sess["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        stream.release()
        with state.lock:
            sess = state.teacher_sessions.get(cam_id)
            if sess is not None and sess.get("stop_event") is stop_event:
                sess["active"] = False


@app.get("/api/teacher/state")
def get_teacher_state() -> dict[str, object]:
    """Return classrooms and real-time attendance progress for teachers."""
    return _teacher_state_snapshot()


@app.post("/api/teacher/start")
def start_teacher_attendance(payload: TeacherControlPayload) -> dict[str, object]:
    """Start a timed (default 5-minute) attendance scan for one classroom."""
    with state.lock:
        cam = next((c for c in state.cameras if c["id"] == payload.cam_id), None)
        if cam is None:
            raise HTTPException(status_code=404, detail="Classroom camera not found.")
        old = state.teacher_sessions.get(payload.cam_id)
        if old is not None:
            old_ev = old.get("stop_event")
            if isinstance(old_ev, threading.Event):
                old_ev.set()

        stop_ev = threading.Event()
        now = time.monotonic()
        state.teacher_sessions[payload.cam_id] = {
            "cam_id": payload.cam_id,
            "stop_event": stop_ev,
            "started_at": now,
            "ends_at": now + float(payload.duration_seconds),
            "active": True,
            "marked_students": [],
            "error": None,
        }
        source = cam["source"]

    threading.Thread(
        target=_run_teacher_attendance_worker,
        args=(payload.cam_id, source, payload.duration_seconds, stop_ev),
        name=f"TeacherScan-{payload.cam_id}",
        daemon=True,
    ).start()
    return _teacher_state_snapshot()


@app.post("/api/teacher/stop")
def stop_teacher_attendance(payload: TeacherControlPayload) -> dict[str, object]:
    """Stop an active teacher attendance scan early."""
    with state.lock:
        sess = state.teacher_sessions.get(payload.cam_id)
        if sess is not None:
            ev = sess.get("stop_event")
            if isinstance(ev, threading.Event):
                ev.set()
            sess["active"] = False
    return _teacher_state_snapshot()


def _serialized_cameras() -> list[dict[str, object]]:
    with state.lock:
        return [
            {
                "id": cam["id"],
                "name": cam["name"],
                "source": core.mask_stream_credentials(cam["source"]),
                "active": (
                    cam["id"] in state.multi_cam_stops
                    and not state.multi_cam_stops[cam["id"]].is_set()
                ),
            }
            for cam in state.cameras
        ]


@app.get("/api/cameras")
def list_cameras() -> dict[str, object]:
    """List saved classroom cameras for the multi-camera grid."""
    return {"cameras": _serialized_cameras()}


@app.post("/api/cameras")
def add_camera(payload: CameraCreatePayload) -> dict[str, object]:
    """Add a classroom camera to the multi-camera grid and persist it."""
    clean_name = payload.name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Camera name cannot be empty.")
    parsed_src = str(core.parse_camera_source(payload.source.strip()))
    cam = {
        "id": uuid.uuid4().hex[:8],
        "name": clean_name,
        "source": parsed_src,
    }
    with state.lock:
        state.cameras.append(cam)
        state.persist_settings()
    return {"status": "added", "camera_id": cam["id"], "cameras": _serialized_cameras()}


@app.delete("/api/cameras/{cam_id}")
def delete_camera(cam_id: str) -> dict[str, object]:
    """Stop and remove a classroom camera from the multi-camera grid."""
    with state.lock:
        stop_ev = state.multi_cam_stops.pop(cam_id, None)
        if stop_ev is not None:
            stop_ev.set()
        state.multi_cam_counts.pop(cam_id, None)
        before = len(state.cameras)
        state.cameras = [c for c in state.cameras if c["id"] != cam_id]
        if len(state.cameras) == before:
            raise HTTPException(status_code=404, detail="Camera not found.")
        state.persist_settings()
    return {"status": "deleted", "cameras": _serialized_cameras()}


@app.post("/api/multi_camera/stop/{cam_id}")
def stop_multi_camera(cam_id: str) -> dict[str, object]:
    """Stop one active camera stream in the multi-camera grid."""
    with state.lock:
        stop_ev = state.multi_cam_stops.get(cam_id)
        if stop_ev is not None:
            stop_ev.set()
    return {"status": "stopped", "camera_id": cam_id}


@app.post("/api/multi_camera/stop_all")
def stop_all_multi_cameras() -> dict[str, object]:
    """Stop all active camera streams in the multi-camera grid."""
    with state.lock:
        for stop_ev in state.multi_cam_stops.values():
            stop_ev.set()
    return {"status": "all_stopped"}


@app.get("/api/multi_camera/stream/{cam_id}")
def multi_camera_stream(cam_id: str) -> StreamingResponse:
    """MJPEG live stream for one camera tile in the multi-camera grid."""
    with state.lock:
        cam = next((c for c in state.cameras if c["id"] == cam_id), None)
    if cam is None:
        raise HTTPException(status_code=404, detail="Camera not found.")
    return StreamingResponse(
        _server_mjpeg_generator(
            mode="attendance",
            enroll_name="",
            target_frames=core.ENROLL_FRAME_COUNT,
            source_override=cam["source"],
            cam_id=cam["id"],
            cam_name=cam["name"],
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.get("/api/state")
def get_state() -> dict[str, object]:
    """Return enrolled profiles, attendance logs, and current parameters."""
    return _snapshot_state()


@app.post("/api/settings")
def update_settings(payload: SettingsPayload) -> dict[str, object]:
    """Update similarity, anti-flicker, liveness, and camera settings."""
    with state.lock:
        state.threshold = float(payload.threshold)
        state.consecutive_required = int(payload.consecutive_required)
        state.liveness_enabled = bool(payload.liveness_enabled)
        state.liveness_threshold = float(payload.liveness_threshold)
        new_det = int(payload.det_size)
        if new_det != state.det_size:
            state.det_size = new_det
            if state.face_app is not None and hasattr(state.face_app, "prepare"):
                _, ctx_id = core.get_execution_providers()
                state.face_app.prepare(ctx_id=ctx_id, det_size=(new_det, new_det))
        if payload.camera_source is not None:
            state.camera_source = core.merge_masked_camera_source(
                payload.camera_source, state.camera_source
            )
        if payload.google_sheets_url is not None:
            state.google_sheets_url = payload.google_sheets_url.strip()
        state.persist_settings()
    return _snapshot_state()


@app.post("/api/camera/reboot")
def reboot_camera() -> dict[str, str]:
    """Reboot a network Hikvision CCTV camera via ISAPI to clear RTSP 500 errors."""
    with state.lock:
        source = state.camera_source
    try:
        msg = core.reboot_hikvision_camera(source)
        return {"status": "ok", "message": msg}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Reboot failed: {exc}") from exc


@app.post("/api/session/reset")
def reset_session(clear_csv: bool = Query(default=False)) -> dict[str, object]:
    """Reset the in-memory session deduplication set (and optionally CSV)."""
    with state.lock:
        state.session_logged.clear()
        state.consecutive_counts.clear()
        state.spoof_events.clear()
        state.spoof_blocked_count = 0
        if clear_csv and os.path.exists(state.attendance_path):
            os.remove(state.attendance_path)
    return _snapshot_state()


@app.delete("/api/enrolled/{name}")
def delete_enrolled(name: str) -> dict[str, object]:
    """Remove an enrolled person from ``embeddings.pkl``."""
    clean_name = name.strip()
    with state.lock:
        db = core.load_embeddings(state.embeddings_path)
        if clean_name not in db:
            raise HTTPException(
                status_code=404, detail=f"'{clean_name}' is not enrolled."
            )
        del db[clean_name]
        core.save_embeddings(db, state.embeddings_path)
        state.consecutive_counts.pop(clean_name, None)
        state.session_logged.discard(clean_name)
        _delete_student_metadata(clean_name)
    return _snapshot_state()


@app.get("/api/attendance/csv")
def download_csv() -> PlainTextResponse:
    """Download ``attendance.csv`` directly from the web UI."""
    if os.path.exists(state.attendance_path):
        with open(state.attendance_path, "r", encoding="utf-8") as f:
            content = f.read()
    else:
        content = "Name,Date,Time\n"
    return PlainTextResponse(
        content=content,
        media_type="text/csv",
        headers={"Content-Disposition": 'attachment; filename="attendance.csv"'},
    )


@app.post("/api/enroll/cancel")
def cancel_enrollment() -> dict[str, str]:
    """Discard any buffered enrollment frames."""
    with state.lock:
        state.enroll_buffers.clear()
    return {"status": "cancelled"}


def _find_duplicate_registration(
    clean_name: str,
    roll_number: str,
    emb: np.ndarray | None,
    emb_db: dict[str, np.ndarray],
    students_db: dict[str, dict[str, object]],
) -> str | None:
    """Return an error message if name, roll number, or face is already registered."""
    name_low = clean_name.lower()
    for existing_name in set(emb_db.keys()) | set(students_db.keys()):
        if existing_name.strip().lower() == name_low:
            return f"'{existing_name}' is already registered. Double registration is not allowed."

    clean_roll = roll_number.strip().lower()
    if clean_roll:
        for existing_name, rec in students_db.items():
            if str(rec.get("roll_number") or "").strip().lower() == clean_roll:
                return f"Roll number '{roll_number.strip()}' is already registered for '{existing_name}'."

    if emb is not None and emb_db:
        matched_name, sim = core._find_best_match(
            emb, emb_db, max(state.threshold, 0.45)
        )
        if matched_name != "Unknown":
            return (
                f"This face is already registered as '{matched_name}' "
                f"({sim * 100:.0f}% match). Double registration is not allowed."
            )
    return None


@app.post("/api/enroll/frame")
async def enroll_frame(
    name: Annotated[str, Form()],
    file: Annotated[UploadFile, File()],
    target_frames: Annotated[int, Form()] = 8,
    reset: Annotated[bool, Form()] = False,
    check_liveness: Annotated[bool, Form()] = True,
    roll_number: Annotated[str, Form()] = "",
    dob: Annotated[str, Form()] = "",
    hostel_name: Annotated[str, Form()] = "",
    branch: Annotated[str, Form()] = "",
    course: Annotated[str, Form()] = "",
    angles_captured: Annotated[str, Form()] = "4 Angles (Front/Left/Right/Down)",
) -> dict[str, object]:
    """Process one enrollment frame for ``name`` and save when complete."""
    clean_name = name.strip()
    if not clean_name:
        raise HTTPException(status_code=400, detail="Name cannot be empty.")

    target_frames = max(1, min(30, int(target_frames)))
    raw = await file.read()
    frame = _decode_uploaded_image(raw)
    face_app = state.get_enroll_face_app()
    with state.lock:
        liv_enabled = state.liveness_enabled
        liv_thresh = state.liveness_threshold
    liveness_detector = (
        state.get_liveness_detector() if (check_liveness and liv_enabled) else None
    )

    with state.lock:
        if reset:
            state.enroll_buffers[clean_name] = []
            state.enroll_best_frames.pop(clean_name, None)

        emb_db = core.load_embeddings(state.embeddings_path)
        students_db = core.load_students_db(state.students_db_path)
        dup_msg = _find_duplicate_registration(
            clean_name, roll_number, None, emb_db, students_db
        )
        if dup_msg:
            state.enroll_buffers.pop(clean_name, None)
            state.enroll_best_frames.pop(clean_name, None)
            return {
                "status": "already_registered",
                "detail": dup_msg,
                "name": clean_name,
                "captured": 0,
                "target": target_frames,
                "frame_width": frame.shape[1],
                "frame_height": frame.shape[0],
                "bbox": None,
            }
        cur_captured = len(state.enroll_buffers.get(clean_name, []))

    # Run AI inference outside state.lock so /api/state and /students stay instant.
    with state.infer_lock:
        faces = face_app.get(frame)
    height, width = frame.shape[:2]

    if not faces:
        return {
            "status": "no_face",
            "name": clean_name,
            "captured": cur_captured,
            "target": target_frames,
            "frame_width": width,
            "frame_height": height,
            "bbox": None,
        }

    if len(faces) > 1:
        return {
            "status": "multiple_faces",
            "detail": "Multiple faces detected! Only 1 person should be in the camera frame.",
            "name": clean_name,
            "captured": cur_captured,
            "target": target_frames,
            "frame_width": width,
            "frame_height": height,
            "bbox": None,
        }

    largest_face = faces[0]
    bbox = list(core._clamp_bbox(largest_face.bbox, frame.shape))
    if target_frames > 1 and min(bbox[2] - bbox[0], bbox[3] - bbox[1]) < 45:
        return {
            "status": "too_far",
            "detail": "Face is too small/far — move closer to the camera.",
            "name": clean_name,
            "captured": cur_captured,
            "target": target_frames,
            "frame_width": width,
            "frame_height": height,
            "bbox": bbox,
        }

    if liveness_detector is not None and liv_enabled:
        live_info = liveness_detector.predict(
            frame, largest_face.bbox, threshold=liv_thresh
        )
        if not live_info["is_real"]:
            with state.lock:
                _record_spoof_events(
                    [
                        {
                            "time": time.strftime("%H:%M:%S"),
                            "attempted_name": f"Enroll:{clean_name}",
                            "similarity": 0.0,
                            "liveness_score": live_info["liveness_score"],
                            "spoof_type": live_info["spoof_type"],
                        }
                    ]
                )
                spoof_cnt = state.spoof_blocked_count
            return {
                "status": "spoof_detected",
                "name": clean_name,
                "captured": cur_captured,
                "target": target_frames,
                "frame_width": width,
                "frame_height": height,
                "bbox": bbox,
                "liveness_score": live_info["liveness_score"],
                "spoof_type": live_info["spoof_type"],
                "spoof_blocked_count": spoof_cnt,
            }

    emb = core._extract_embedding(largest_face)
    with state.lock:
        emb_db = core.load_embeddings(state.embeddings_path)
        students_db = core.load_students_db(state.students_db_path)
        if emb is not None:
            face_dup = _find_duplicate_registration(
                clean_name, roll_number, emb, emb_db, students_db
            )
            if face_dup:
                state.enroll_buffers.pop(clean_name, None)
                state.enroll_best_frames.pop(clean_name, None)
                return {
                    "status": "already_registered",
                    "detail": face_dup,
                    "name": clean_name,
                    "captured": 0,
                    "target": target_frames,
                    "frame_width": width,
                    "frame_height": height,
                    "bbox": bbox,
                }
            buf = state.enroll_buffers.setdefault(clean_name, [])
            buf.append(emb)
            area = float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            prev_best = state.enroll_best_frames.get(clean_name)
            if prev_best is None or area > prev_best[0]:
                state.enroll_best_frames[clean_name] = (area, frame.copy(), bbox)
        else:
            buf = state.enroll_buffers.setdefault(clean_name, [])

        captured = len(buf)
        if captured < target_frames:
            return {
                "status": "capturing",
                "name": clean_name,
                "captured": captured,
                "target": target_frames,
                "frame_width": width,
                "frame_height": height,
                "bbox": bbox,
            }

        grp = max(1, target_frames // 4) if target_frames >= 4 else target_frames
        template = core.build_multi_angle_templates(buf, group_size=grp)
        state.enroll_buffers.pop(clean_name, None)
        best_entry = state.enroll_best_frames.pop(clean_name, None)
        if template is None:
            raise HTTPException(
                status_code=422, detail="Failed to compute face embedding."
            )

        emb_db[clean_name] = template
        core.save_embeddings(emb_db, state.embeddings_path)

        best_frame = best_entry[1] if best_entry is not None else frame
        best_bbox = best_entry[2] if best_entry is not None else bbox
        student_rec = _upsert_student_record(
            clean_name=clean_name,
            roll_number=roll_number,
            dob=dob,
            hostel_name=hostel_name,
            branch=branch,
            course=course,
            angles_captured=angles_captured
            if target_frames >= 8
            else "Single Photo",
            frame=best_frame,
            bbox=best_bbox,
        )

        _sync_student_async(student_rec)

        return {
            "status": "complete",
            "name": clean_name,
            "captured": captured,
            "target": target_frames,
            "frame_width": width,
            "frame_height": height,
            "bbox": bbox,
            "enrolled": sorted(emb_db.keys()),
            "student": student_rec,
        }


@app.post("/api/attendance/frame")
async def attendance_frame(
    file: Annotated[UploadFile, File()],
) -> dict[str, object]:
    """Detect, verify anti-spoof liveness, and recognize faces in one frame."""
    raw = await file.read()
    frame = _decode_uploaded_image(raw)
    height, width = frame.shape[:2]
    face_app = state.get_face_app()
    liveness_detector = (
        state.get_liveness_detector() if state.liveness_enabled else None
    )

    with state.lock:
        db = core.load_embeddings(state.embeddings_path)
        threshold = state.threshold
        req_streak = state.consecutive_required
        liv_enabled = state.liveness_enabled
        liv_thresh = state.liveness_threshold
        att_path = state.attendance_path
        counts_copy = dict(state.consecutive_counts)
        logged_copy = set(state.session_logged)

    if not db:
        with state.infer_lock:
            faces = face_app.get(frame)
        detections = []
        new_spoofs: list[dict[str, object]] = []
        for face in faces or []:
            if liveness_detector is not None:
                live_info = liveness_detector.predict(
                    frame, face.bbox, threshold=liv_thresh
                )
            else:
                live_info = {
                    "is_real": True,
                    "liveness_score": 1.0,
                    "spoof_type": "Disabled",
                }
            is_real = bool(live_info["is_real"])
            is_spoof = not is_real
            if is_spoof:
                new_spoofs.append(
                    {
                        "time": time.strftime("%H:%M:%S"),
                        "attempted_name": "Unknown",
                        "similarity": 0.0,
                        "liveness_score": live_info["liveness_score"],
                        "spoof_type": live_info["spoof_type"],
                    }
                )
            detections.append(
                {
                    "bbox": list(core._clamp_bbox(face.bbox, frame.shape)),
                    "name": "Unknown (No profiles enrolled)",
                    "score": 0.0,
                    "streak": 0,
                    "marked": False,
                    "is_real": is_real,
                    "spoof": is_spoof,
                    "liveness_score": live_info["liveness_score"],
                    "spoof_type": live_info["spoof_type"],
                }
            )
        with state.lock:
            _record_spoof_events(new_spoofs)
            return {
                "status": "empty_db",
                "frame_width": width,
                "frame_height": height,
                "detections": detections,
                "newly_marked": [],
                "consecutive_required": state.consecutive_required,
                "liveness_enabled": state.liveness_enabled,
                "liveness_threshold": round(state.liveness_threshold, 2),
                "session_logged": sorted(state.session_logged),
                "attendance_rows": _read_attendance_rows(state.attendance_path),
                "spoof_blocked_count": state.spoof_blocked_count,
                "recent_spoofs": list(reversed(state.spoof_events[-10:])),
            }

    new_spoofs = []
    with state.infer_lock:
        detections, newly_marked = core.process_attendance_frame(
            frame=frame,
            face_app=face_app,
            db=db,
            consecutive_counts=counts_copy,
            session_logged=logged_copy,
            threshold=threshold,
            consecutive_required=req_streak,
            attendance_path=att_path,
            liveness_detector=liveness_detector,
            liveness_threshold=liv_thresh,
            require_liveness=liv_enabled,
            spoof_events=new_spoofs,
        )
    with state.lock:
        state.consecutive_counts.clear()
        state.consecutive_counts.update(counts_copy)
        state.session_logged.update(newly_marked)
        _record_spoof_events(new_spoofs)
        _record_live_detections(detections)
        if newly_marked:
            _sync_attendance_async(newly_marked, camera_label="Browser/Photo")
        serializable_dets = [
            {
                "bbox": list(det["bbox"]),  # type: ignore[arg-type]
                "name": det["name"],
                "score": det["score"],
                "streak": det["streak"],
                "marked": det["marked"],
                "is_real": det["is_real"],
                "spoof": det["spoof"],
                "liveness_score": det["liveness_score"],
                "spoof_type": det["spoof_type"],
            }
            for det in detections
        ]
        return {
            "status": "ok",
            "frame_width": width,
            "frame_height": height,
            "detections": serializable_dets,
            "newly_marked": newly_marked,
            "consecutive_required": state.consecutive_required,
            "liveness_enabled": state.liveness_enabled,
            "liveness_threshold": round(state.liveness_threshold, 2),
            "session_logged": sorted(state.session_logged),
            "attendance_rows": _read_attendance_rows(state.attendance_path),
            "spoof_blocked_count": state.spoof_blocked_count,
            "recent_spoofs": list(reversed(state.spoof_events[-10:])),
        }


def _server_mjpeg_generator(
    mode: str,
    enroll_name: str,
    target_frames: int,
    source_override: str | None = None,
    cam_id: str | None = None,
    cam_name: str | None = None,
) -> Iterator[bytes]:
    """Stream annotated frames from Python's local webcam or RTSP CCTV stream."""
    face_app = state.get_face_app()
    liveness_detector = (
        state.get_liveness_detector() if state.liveness_enabled else None
    )
    if cam_id is not None:
        with state.lock:
            prev_stop = state.multi_cam_stops.get(cam_id)
            if prev_stop is not None:
                prev_stop.set()
            stop_ev = threading.Event()
            state.multi_cam_stops[cam_id] = stop_ev
            counts_store = state.multi_cam_counts.setdefault(cam_id, {})
        raw_source = (
            core.parse_camera_source(source_override)
            if source_override is not None
            else state.camera_source
        )
    else:
        # Wait briefly if a prior stream is still releasing the camera handle.
        for _ in range(30):
            if not state.server_cam_active:
                break
            time.sleep(0.05)
        state.server_cam_stop.clear()
        state.server_cam_active = True
        stop_ev = state.server_cam_stop
        counts_store = state.consecutive_counts
        raw_source = (
            core.merge_masked_camera_source(source_override, state.camera_source)
            if source_override is not None and source_override.strip()
            else state.camera_source
        )

    try:
        stream = core.ThreadedVideoStream(raw_source, opener=core._open_webcam)
    except RuntimeError as exc:
        if cam_id is None:
            state.server_cam_active = False
        else:
            stop_ev.set()
        err_img = np.zeros((360, 640, 3), dtype=np.uint8)
        core._draw_label(err_img, str(exc)[:68], (20, 180), (0, 0, 255), 0.58)
        ok, buf = cv2.imencode(".jpg", err_img)
        if ok:
            yield (
                b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
        return

    current_mode = mode
    clean_name = enroll_name.strip()
    captured_embs: list[np.ndarray] = []

    # Async attendance inference state so video streams smoothly at ~15-20 FPS
    # without stalling on CPU ONNX calls.
    det_lock = threading.Lock()
    latest_detections: list[dict[str, object]] = []
    latest_det_ts = 0.0
    latest_enrolled_count = 0
    latest_marked_count = 0
    latest_req_streak = state.consecutive_required
    infer_busy = threading.Event()
    first_attendance_done = False

    def _run_attendance_pass(work_frame: np.ndarray) -> None:
        nonlocal \
            latest_detections, \
            latest_det_ts, \
            latest_enrolled_count, \
            latest_marked_count, \
            latest_req_streak
        try:
            with state.lock:
                db = core.load_embeddings(state.embeddings_path)
                threshold = state.threshold
                req_streak = state.consecutive_required
                liv_enabled = state.liveness_enabled
                liv_thresh = state.liveness_threshold
                att_path = state.attendance_path
                det_sz = state.det_size
                live_det = (
                    (liveness_detector or state.get_liveness_detector())
                    if liv_enabled
                    else None
                )
                counts_copy = dict(counts_store)
                logged_copy = set(state.session_logged)

            if not db:
                with det_lock:
                    latest_detections = []
                    latest_det_ts = time.monotonic()
                    latest_enrolled_count = 0
                    latest_marked_count = len(logged_copy)
                    latest_req_streak = req_streak
                return

            # Keep up to max(960, det_size) width so 1280px long-distance mode stays sharp
            max_infer_width = max(960, int(det_sz))
            infer_frame = work_frame
            scale_back = 1.0
            if work_frame.shape[1] > max_infer_width:
                scale_back = float(work_frame.shape[1]) / float(max_infer_width)
                infer_frame = cv2.resize(
                    work_frame,
                    (max_infer_width, max(1, int(work_frame.shape[0] / scale_back))),
                )

            new_spoofs: list[dict[str, object]] = []
            with state.infer_lock:
                dets, newly_marked = core.process_attendance_frame(
                    frame=infer_frame,
                    face_app=face_app,
                    db=db,
                    consecutive_counts=counts_copy,
                    session_logged=logged_copy,
                    threshold=threshold,
                    consecutive_required=req_streak,
                    attendance_path=att_path,
                    liveness_detector=live_det,
                    liveness_threshold=liv_thresh,
                    require_liveness=liv_enabled,
                    spoof_events=new_spoofs,
                )
            if scale_back != 1.0:
                for det in dets:
                    x1, y1, x2, y2 = det["bbox"]  # type: ignore[misc]
                    det["bbox"] = (
                        int(x1 * scale_back),
                        int(y1 * scale_back),
                        int(x2 * scale_back),
                        int(y2 * scale_back),
                    )
            with state.lock:
                counts_store.clear()
                counts_store.update(counts_copy)
                state.session_logged.update(newly_marked)
                _record_spoof_events(new_spoofs)
                if cam_name:
                    for d in dets:
                        d["camera"] = cam_name
                _record_live_detections(dets)
                if newly_marked:
                    _sync_attendance_async(
                        newly_marked, camera_label=cam_name or "RTSP/CCTV"
                    )
                marked_now = len(state.session_logged)

            with det_lock:
                latest_detections = dets
                latest_det_ts = time.monotonic()
                latest_enrolled_count = len(db)
                latest_marked_count = marked_now
                latest_req_streak = req_streak
        finally:
            infer_busy.clear()

    try:
        while not stop_ev.is_set():
            ret, frame = stream.read(timeout=1.0)
            if not ret or frame is None:
                time.sleep(0.02)
                continue

            if current_mode == "enroll" and clean_name:
                with state.lock:
                    live_det = (
                        (liveness_detector or state.get_liveness_detector())
                        if state.liveness_enabled
                        else None
                    )
                    liv_thresh = state.liveness_threshold

                faces = face_app.get(frame)
                if not faces:
                    core._draw_label(
                        frame,
                        "No face detected - look at camera",
                        (20, 35),
                        (0, 0, 255),
                        0.7,
                    )
                else:
                    largest = max(faces, key=core._bbox_area)
                    x1, y1, x2, y2 = core._clamp_bbox(largest.bbox, frame.shape)
                    is_real = True
                    live_score = 1.0
                    spoof_type = "Disabled"
                    if live_det is not None:
                        live_info = live_det.predict(
                            frame,
                            largest.bbox,
                            threshold=liv_thresh,
                        )
                        is_real = bool(live_info["is_real"])
                        live_score = float(live_info["liveness_score"])
                        spoof_type = str(live_info["spoof_type"])

                    if not is_real:
                        with state.lock:
                            _record_spoof_events(
                                [
                                    {
                                        "time": time.strftime("%H:%M:%S"),
                                        "attempted_name": f"Enroll:{clean_name}",
                                        "similarity": 0.0,
                                        "liveness_score": live_score,
                                        "spoof_type": spoof_type,
                                    }
                                ]
                            )
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        core._draw_label(
                            frame,
                            f"SPOOF BLOCKED ({spoof_type} {live_score:.2f})",
                            (20, 35),
                            (0, 0, 255),
                            0.7,
                        )
                    else:
                        emb = core._extract_embedding(largest)
                        if emb is not None:
                            captured_embs.append(emb)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        core._draw_label(
                            frame,
                            f"Enrolling {clean_name}: "
                            f"{len(captured_embs)}/{target_frames}",
                            (20, 35),
                            (0, 255, 0),
                            0.8,
                        )
                if len(captured_embs) >= target_frames:
                    template = core.average_normalized_embedding(captured_embs)
                    if template is not None:
                        with state.lock:
                            db = core.load_embeddings(state.embeddings_path)
                            db[clean_name] = template
                            core.save_embeddings(db, state.embeddings_path)
                    captured_embs.clear()
                    current_mode = "attendance"
            else:
                if not first_attendance_done and cam_id is None:
                    infer_busy.set()
                    _run_attendance_pass(frame.copy())
                    first_attendance_done = True
                elif not infer_busy.is_set():
                    first_attendance_done = True
                    infer_busy.set()
                    infer_busy.set()
                    threading.Thread(
                        target=_run_attendance_pass,
                        args=(frame.copy(),),
                        daemon=True,
                    ).start()

                with det_lock:
                    box_fresh = (time.monotonic() - latest_det_ts) <= 0.65
                    dets_snap = list(latest_detections) if box_fresh else []
                    enrolled_cnt = latest_enrolled_count
                    marked_cnt = latest_marked_count
                    req_streak = latest_req_streak

                if enrolled_cnt == 0:
                    core._draw_label(
                        frame,
                        "No enrolled faces yet - open /register to add people",
                        (20, 35),
                        (0, 200, 255),
                        0.65,
                    )
                else:
                    hud_src = (
                        cam_name
                        if cam_name
                        else (
                            "RTSP/CCTV"
                            if core.is_network_stream(raw_source)
                            else "Server Camera"
                        )
                    )
                    core.annotate_attendance_frame(
                        frame=frame,
                        detections=dets_snap,
                        enrolled_count=enrolled_cnt,
                        marked_count=marked_cnt,
                        consecutive_required=req_streak,
                        hud_hint=hud_src,
                    )

            disp_max_w = 520 if cam_id else 960
            jpeg_quality = 55 if cam_id else 70
            display_frame = frame
            if frame.shape[1] > disp_max_w:
                scale = float(disp_max_w) / float(frame.shape[1])
                display_frame = cv2.resize(
                    frame, (disp_max_w, max(1, int(frame.shape[0] * scale)))
                )
            ok, encoded = cv2.imencode(
                ".jpg", display_frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
            )
            if ok:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + encoded.tobytes()
                    + b"\r\n"
                )
            time.sleep(0.08 if cam_id else 0.035)
    finally:
        stream.release()
        if cam_id is None:
            state.server_cam_active = False
        else:
            stop_ev.set()


@app.get("/api/server_camera/stream")
def server_camera_stream(
    mode: str = Query(default="attendance"),
    name: str = Query(default=""),
    target_frames: int = Query(default=core.ENROLL_FRAME_COUNT, ge=1, le=30),
    source: str | None = Query(default=None),
) -> StreamingResponse:
    """MJPEG live stream using Python's local OpenCV webcam or RTSP CCTV URL."""
    return StreamingResponse(
        _server_mjpeg_generator(mode, name, target_frames, source),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.post("/api/server_camera/stop")
def stop_server_camera() -> dict[str, bool]:
    """Stop the server-side OpenCV webcam stream and release camera 0."""
    state.server_cam_stop.set()
    return {"stopped": True}


BASE_CSS = """
    :root {
      --bg: #0b1120;
      --panel: #111827;
      --panel-alt: #1f2937;
      --border: #283548;
      --text: #f3f4f6;
      --muted: #9ca3af;
      --accent: #38bdf8;
      --green: #22c55e;
      --amber: #f59e0b;
      --red: #ef4444;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.45;
    }
    .container {
      max-width: 1280px;
      margin: 0 auto;
      padding: 20px;
    }
    header {
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 12px;
      margin-bottom: 14px;
      padding-bottom: 14px;
      border-bottom: 1px solid var(--border);
    }
    h1 {
      margin: 0;
      font-size: 1.4rem;
      font-weight: 700;
      letter-spacing: -0.02em;
    }
    .subtitle {
      color: var(--muted);
      font-size: 0.88rem;
      margin-top: 2px;
    }
    .nav-tabs {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 18px;
    }
    .nav-tab {
      text-decoration: none;
      padding: 8px 16px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--muted);
      font-size: 0.88rem;
      font-weight: 600;
      transition: background 0.15s, color 0.15s, border-color 0.15s;
    }
    .nav-tab:hover {
      color: var(--text);
      background: var(--panel-alt);
    }
    .nav-tab.active {
      color: #fff;
      background: #0284c7;
      border-color: #0ea5e9;
    }
    .pills {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .pill {
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 6px 12px;
      font-size: 0.82rem;
      font-weight: 600;
    }
    .pill.accent { color: var(--accent); border-color: rgba(56,189,248,.35); }
    .pill.green { color: var(--green); border-color: rgba(34,197,94,.35); }
    .pill.red { color: var(--red); border-color: rgba(239,68,68,.35); }
    .toggle-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 12px;
      font-size: 0.88rem;
    }
    .toggle-row label {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      cursor: pointer;
    }
    .source-row {
      display: flex;
      gap: 8px;
      margin-bottom: 12px;
      align-items: center;
    }
    .source-row input[type="text"] {
      font-size: 0.84rem;
      padding: 7px 10px;
    }

    .layout {
      display: grid;
      grid-template-columns: 1.55fr 1fr;
      gap: 20px;
      align-items: start;
    }
    @media (max-width: 960px) {
      .layout { grid-template-columns: 1fr; }
    }
    .card {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 16px;
    }
    .card h2 {
      margin: 0 0 12px 0;
      font-size: 1rem;
      font-weight: 600;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 8px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }
    button, .file-btn, .btn-link {
      appearance: none;
      text-decoration: none;
      border: 1px solid var(--border);
      background: var(--panel-alt);
      color: var(--text);
      padding: 8px 14px;
      border-radius: 8px;
      font-size: 0.88rem;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s, transform 0.05s;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }
    button:hover, .file-btn:hover, .btn-link:hover {
      background: #2b384c;
      border-color: #3f526d;
    }
    button:active { transform: translateY(1px); }
    button:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-primary {
      background: #0284c7;
      border-color: #0ea5e9;
      color: #fff;
    }
    .btn-primary:hover { background: #0369a1; }
    .btn-green {
      background: #15803d;
      border-color: #22c55e;
      color: #fff;
    }
    .btn-green:hover { background: #166534; }
    .btn-danger {
      background: #991b1b;
      border-color: #ef4444;
      color: #fff;
    }
    .btn-danger:hover { background: #7f1d1d; }

    .stage-wrap {
      position: relative;
      width: 100%;
      aspect-ratio: 4 / 3;
      background: #050811;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      align-items: center;
      justify-content: center;
    }
    #webcamVideo, #serverImg, #photoPreview {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: none;
    }
    #overlayCanvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .placeholder {
      text-align: center;
      color: var(--muted);
      padding: 24px;
      max-width: 400px;
    }
    .live-scan-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .live-scan-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      padding: 9px 12px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #090e1a;
      font-size: 0.88rem;
    }
    .live-scan-item.marked {
      border-color: rgba(34, 197, 94, 0.55);
      background: rgba(34, 197, 94, 0.12);
    }
    .live-scan-item.scanning {
      border-color: rgba(59, 130, 246, 0.55);
      background: rgba(59, 130, 246, 0.12);
    }
    .live-scan-item.spoof {
      border-color: rgba(239, 68, 68, 0.55);
      background: rgba(239, 68, 68, 0.12);
    }
    .live-scan-name { font-weight: 700; }
    .live-scan-meta { color: var(--muted); font-size: 0.78rem; }
    .placeholder strong {
      display: block;
      color: var(--text);
      margin-bottom: 6px;
      font-size: 1rem;
    }
    .status-bar {
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 8px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      font-size: 0.88rem;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 10px;
    }
    .enroll-row {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-bottom: 12px;
    }
    input[type="text"] {
      flex: 1;
      min-width: 180px;
      padding: 9px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #090e1a;
      color: var(--text);
      font-size: 0.92rem;
    }
    input[type="text"]:focus {
      outline: 2px solid rgba(56,189,248,.4);
      border-color: var(--accent);
    }
    .progress-track {
      margin-top: 10px;
      height: 8px;
      background: #090e1a;
      border-radius: 999px;
      overflow: hidden;
      display: none;
    }
    .progress-fill {
      height: 100%;
      width: 0%;
      background: linear-gradient(90deg, #0ea5e9, #22c55e);
      transition: width 0.15s ease;
    }
    .side-stack {
      display: flex;
      flex-direction: column;
      gap: 16px;
    }
    .slider-group {
      margin-bottom: 12px;
    }
    .slider-group:last-child { margin-bottom: 0; }
    .slider-label {
      display: flex;
      justify-content: space-between;
      font-size: 0.85rem;
      margin-bottom: 4px;
      color: var(--muted);
    }
    .slider-label strong { color: var(--text); }
    input[type="range"] { width: 100%; accent-color: var(--accent); }

    .badge-list {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
    }
    .profile-badge {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      background: var(--panel-alt);
      border: 1px solid var(--border);
      border-radius: 999px;
      padding: 5px 10px 5px 12px;
      font-size: 0.85rem;
    }
    .profile-badge.marked {
      border-color: rgba(34,197,94,.5);
      background: rgba(34,197,94,.1);
    }
    .profile-badge button {
      padding: 0 5px;
      border: none;
      background: transparent;
      color: var(--muted);
      font-size: 0.95rem;
      line-height: 1;
    }
    .profile-badge button:hover { color: var(--red); background: transparent; }

    .table-wrap {
      max-height: 280px;
      overflow-y: auto;
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 0.85rem;
    }
    th, td {
      text-align: left;
      padding: 8px 10px;
      border-bottom: 1px solid var(--border);
    }
    th {
      position: sticky;
      top: 0;
      background: var(--panel-alt);
      color: var(--muted);
      font-weight: 600;
    }
    tr:last-child td { border-bottom: none; }
    .empty-note { color: var(--muted); font-size: 0.85rem; }
    .tips-list {
      margin: 0;
      padding-left: 18px;
      color: var(--muted);
      font-size: 0.88rem;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .tips-list strong { color: var(--text); }
"""


WEB_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Face Recognition Attendance System</title>
  <style>
__BASE_CSS__
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Face Recognition Attendance System</h1>
        <div class="subtitle">InsightFace <code>buffalo_sc</code> · MiniFASNet Anti-Spoof (No Proxy) · Webcam &amp; RTSP CCTV</div>
      </div>
      <div class="pills">
        <span class="pill accent" id="modelPill">Model: buffalo_sc + Anti-Spoof</span>
        <span class="pill" id="enrolledPill">Enrolled: 0</span>
        <span class="pill green" id="markedPill">Marked: 0</span>
        <span class="pill red" id="spoofPill">Spoofs Blocked: 0</span>
      </div>
    </header>

    <nav class="nav-tabs">
      <a class="nav-tab active" href="/">Live Attendance</a>
      <a class="nav-tab" href="/multi">Multi-Camera Grid</a>
      <a class="nav-tab" href="/teacher-dashboard">Teacher Dashboard</a>
      <a class="nav-tab" href="/students">Students Directory</a>
      <a class="nav-tab" href="/register">+ Register Face</a>
    </nav>

    <div class="layout">
      <section class="card">
        <div class="toolbar">
          <button id="btnBrowserCam" class="btn-green">Start Browser Camera</button>
          <button id="btnServerCam">Use Python / CCTV Stream</button>
          <label class="file-btn">
            Test Photo
            <input type="file" id="photoInput" accept="image/*" hidden />
          </label>
          <button id="btnStopCam" class="btn-danger" disabled>Stop Camera</button>
        </div>

        <div class="source-row">
          <input type="text" id="cameraSourceInput" placeholder="Camera source: 0 or rtsp://user:pass@192.168.1.50:554/Streaming/Channels/101" value="0" />
          <button id="btnApplySource" type="button">Set Source</button>
          <button id="btnRebootCam" type="button" title="Reboot Hikvision CCTV if RTSP 554 is stuck">Reboot CCTV</button>
        </div>

        <div class="stage-wrap">
          <div class="placeholder" id="stagePlaceholder">
            <strong>Ready to Test</strong>
            Click <b>Start Browser Camera</b> (recommended) or <b>Use Laptop Camera (Python)</b> to begin live multi-face recognition, or upload a photo with <b>Test Photo</b>.
          </div>
          <video id="webcamVideo" autoplay playsinline muted></video>
          <img id="serverImg" alt="Server Webcam Feed" />
          <img id="photoPreview" alt="Uploaded Photo" />
          <canvas id="overlayCanvas"></canvas>
        </div>

        <div class="status-bar">
          <span id="statusText">Idle — waiting for camera or photo.</span>
          <span id="fpsText" style="color: var(--muted); font-size: 0.8rem;"></span>
        </div>
      </section>

      <aside class="side-stack">
        <section class="card">
          <h2>
            <span>Live Scanned Now</span>
            <span class="empty-note" id="liveScanHint">Waiting for faces...</span>
          </h2>
          <div class="live-scan-list" id="liveScanList">
            <span class="empty-note">No face in view yet.</span>
          </div>
        </section>

        <section class="card">
          <h2>Detection &amp; Anti-Spoof Settings</h2>
          <div class="toggle-row">
            <label>
              <input type="checkbox" id="livenessToggle" checked />
              <span><strong>Anti-Spoof Liveness</strong> (Block Phone / Photo Proxy)</span>
            </label>
          </div>
          <div class="slider-group">
            <div class="slider-label">
              <span>Liveness Threshold (Real Face Min)</span>
              <strong id="livenessVal">0.45</strong>
            </div>
            <input type="range" id="livenessSlider" min="0.20" max="0.90" step="0.01" value="0.45" />
          </div>
          <div class="slider-group">
            <div class="slider-label">
              <span>Cosine Similarity Threshold</span>
              <strong id="thresholdVal">0.40</strong>
            </div>
            <input type="range" id="thresholdSlider" min="0.20" max="0.70" step="0.01" value="0.40" />
          </div>
          <div class="slider-group">
            <div class="slider-label">
              <span>Anti-Flicker Consecutive Frames</span>
              <strong id="streakVal">3</strong>
            </div>
            <input type="range" id="streakSlider" min="1" max="10" step="1" value="3" />
          </div>
          <div class="slider-group">
            <div class="slider-label">
              <span>Detection Speed / Resolution</span>
              <strong id="detSizeVal">480px (Fast)</strong>
            </div>
            <select id="detSizeSelect" style="width: 100%; padding: 8px 10px; border-radius: 8px; border: 1px solid var(--border); background: #090e1a; color: var(--text);">
              <option value="480" selected>480px — Fast CPU (Doorway / Close)</option>
              <option value="640">640px — Balanced</option>
              <option value="960">960px — Distant / Wide Classroom</option>
              <option value="1280">1280px — Long Distance CCTV (Best Range)</option>
            </select>
          </div>
        </section>

        <section class="card">
          <h2>
            <span>Blocked Proxy / Spoof Attempts</span>
            <span class="empty-note" id="spoofHint">Never marked present</span>
          </h2>
          <div class="table-wrap" style="max-height: 150px;">
            <table>
              <thead>
                <tr><th>Attempted</th><th>Type</th><th>Live</th><th>Time</th></tr>
              </thead>
              <tbody id="spoofBody">
                <tr><td colspan="4" class="empty-note">No proxy attempts blocked.</td></tr>
              </tbody>
            </table>
          </div>
        </section>

        <section class="card">
          <h2>
            <span>Enrolled Profiles</span>
            <a href="/register" class="btn-link btn-primary" style="padding: 4px 10px; font-size: 0.78rem;">+ Register New Face</a>
          </h2>
          <div class="badge-list" id="enrolledList">
            <span class="empty-note">No faces enrolled yet.</span>
          </div>
        </section>

        <section class="card">
          <h2>
            <span>Attendance Log (attendance.csv)</span>
            <span style="display: flex; gap: 6px;">
              <button id="btnResetSession" style="padding: 4px 10px; font-size: 0.78rem;">Reset Session</button>
              <button id="btnClearCsv" style="padding: 4px 10px; font-size: 0.78rem;">Clear CSV</button>
              <a href="/api/attendance/csv" style="text-decoration: none;">
                <button type="button" style="padding: 4px 10px; font-size: 0.78rem;">Download</button>
              </a>
            </span>
          </h2>
          <div class="table-wrap">
            <table>
              <thead>
                <tr><th>Name</th><th>Date</th><th>Time</th></tr>
              </thead>
              <tbody id="attendanceBody">
                <tr><td colspan="3" class="empty-note">No attendance marked yet.</td></tr>
              </tbody>
            </table>
          </div>
        </section>
      </aside>
    </div>
  </div>

  <script>
    const videoEl = document.getElementById("webcamVideo");
    const serverImgEl = document.getElementById("serverImg");
    const photoPreviewEl = document.getElementById("photoPreview");
    const overlayCanvas = document.getElementById("overlayCanvas");
    const overlayCtx = overlayCanvas.getContext("2d");
    const placeholderEl = document.getElementById("stagePlaceholder");
    const offscreenCanvas = document.createElement("canvas");
    const offscreenCtx = offscreenCanvas.getContext("2d");

    const btnBrowserCam = document.getElementById("btnBrowserCam");
    const btnServerCam = document.getElementById("btnServerCam");
    const btnStopCam = document.getElementById("btnStopCam");
    const photoInput = document.getElementById("photoInput");
    const statusText = document.getElementById("statusText");
    const fpsText = document.getElementById("fpsText");

    const thresholdSlider = document.getElementById("thresholdSlider");
    const thresholdVal = document.getElementById("thresholdVal");
    const streakSlider = document.getElementById("streakSlider");
    const streakVal = document.getElementById("streakVal");
    const livenessToggle = document.getElementById("livenessToggle");
    const livenessSlider = document.getElementById("livenessSlider");
    const livenessVal = document.getElementById("livenessVal");
    const cameraSourceInput = document.getElementById("cameraSourceInput");
    const btnApplySource = document.getElementById("btnApplySource");
    const btnRebootCam = document.getElementById("btnRebootCam");
    const detSizeSelect = document.getElementById("detSizeSelect");
    const detSizeVal = document.getElementById("detSizeVal");

    let activeSource = "none"; // "none" | "browser" | "server" | "photo"
    let mediaStream = null;
    let loopRunning = false;
    let serverPollTimer = null;

    function setStatus(msg) {
      statusText.textContent = msg;
    }

    function clearOverlay() {
      overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    function showStage(kind) {
      placeholderEl.style.display = kind === "none" ? "block" : "none";
      videoEl.style.display = kind === "browser" ? "block" : "none";
      serverImgEl.style.display = kind === "server" ? "block" : "none";
      photoPreviewEl.style.display = kind === "photo" ? "block" : "none";
      btnStopCam.disabled = kind === "none" || kind === "photo";
      if (kind === "server") {
        btnServerCam.classList.add("btn-green");
        btnBrowserCam.classList.remove("btn-green");
      } else {
        btnServerCam.classList.remove("btn-green");
        btnBrowserCam.classList.add("btn-green");
      }
    }

    function renderState(data) {
      document.getElementById("enrolledPill").textContent = `Enrolled: ${data.enrolled.length}`;
      document.getElementById("markedPill").textContent = `Marked: ${data.session_logged.length}`;
      document.getElementById("spoofPill").textContent = `Spoofs Blocked: ${data.spoof_blocked_count || 0}`;
      thresholdSlider.value = data.threshold;
      thresholdVal.textContent = Number(data.threshold).toFixed(2);
      streakSlider.value = data.consecutive_required;
      streakVal.textContent = data.consecutive_required;
      if (typeof data.liveness_enabled === "boolean") {
        livenessToggle.checked = data.liveness_enabled;
      }
      if (data.liveness_threshold !== undefined) {
        livenessSlider.value = data.liveness_threshold;
        livenessVal.textContent = Number(data.liveness_threshold).toFixed(2);
      }
      if (data.det_size !== undefined) {
        detSizeSelect.value = String(data.det_size);
        detSizeVal.textContent =
          data.det_size <= 480
            ? `${data.det_size}px (Fast)`
            : data.det_size >= 1280
            ? `${data.det_size}px (Long Range)`
            : `${data.det_size}px`;
      }
      if (data.device) {
        document.getElementById("modelPill").textContent = `Model: ${data.model_pack} (${data.device} · ${data.det_size || 480}px)`;
      }
      if (data.camera_source !== undefined && document.activeElement !== cameraSourceInput) {
        cameraSourceInput.value = String(data.camera_source);
      }

      const listEl = document.getElementById("enrolledList");
      listEl.innerHTML = "";
      if (data.enrolled.length === 0) {
        listEl.innerHTML = '<span class="empty-note">No faces enrolled yet.</span>';
      } else {
        const markedSet = new Set(data.session_logged);
        data.enrolled.forEach((name) => {
          const badge = document.createElement("span");
          badge.className = "profile-badge" + (markedSet.has(name) ? " marked" : "");
          const label = document.createElement("span");
          label.textContent = name + (markedSet.has(name) ? " ✓" : "");
          const delBtn = document.createElement("button");
          delBtn.textContent = "×";
          delBtn.title = `Remove ${name}`;
          delBtn.onclick = async () => {
            const res = await fetch(`/api/enrolled/${encodeURIComponent(name)}`, { method: "DELETE" });
            if (res.ok) renderState(await res.json());
          };
          badge.appendChild(label);
          badge.appendChild(delBtn);
          listEl.appendChild(badge);
        });
      }

      renderAttendanceTable(data.attendance_rows);
      renderSpoofTable(data.recent_spoofs || []);
      renderLiveScanned(data.live_detections || [], data.consecutive_required || 2);
    }

    function renderLiveScanned(dets, reqStreak) {
      const listEl = document.getElementById("liveScanList");
      const hintEl = document.getElementById("liveScanHint");
      if (!listEl || !hintEl) return;
      listEl.innerHTML = "";
      if (!dets || dets.length === 0) {
        hintEl.textContent = "Waiting for faces...";
        listEl.innerHTML = '<span class="empty-note">No face in view yet.</span>';
        return;
      }
      hintEl.textContent = `${dets.length} face${dets.length > 1 ? "s" : ""} in view`;
      dets.forEach((d) => {
        const item = document.createElement("div");
        const isSpoof = Boolean(d.spoof);
        const isKnown = d.name && !String(d.name).startsWith("Unknown");
        const cls = isSpoof ? "spoof" : d.marked ? "marked" : isKnown ? "scanning" : "";
        item.className = "live-scan-item" + (cls ? " " + cls : "");

        const left = document.createElement("div");
        left.className = "live-scan-name";
        left.style.color = isSpoof ? "var(--red)" : d.marked ? "var(--green)" : isKnown ? "#93c5fd" : "var(--muted)";
        left.textContent = isSpoof
          ? `SPOOF: ${d.name}`
          : d.marked
          ? `${d.name} ✓`
          : String(d.name || "Unknown");

        const right = document.createElement("div");
        right.className = "live-scan-meta";
        if (isSpoof) {
          right.textContent = `${d.spoof_type || "Spoof"} · Live ${Number(d.liveness_score || 0).toFixed(2)}`;
        } else if (d.marked) {
          right.textContent = `Marked Present · ${Math.round(Number(d.score || 0) * 100)}%`;
        } else if (isKnown) {
          right.textContent = `Scanning ${d.streak || 0}/${reqStreak} · ${Math.round(Number(d.score || 0) * 100)}%`;
        } else {
          right.textContent = `Unrecognized · ${Math.round(Number(d.score || 0) * 100)}%`;
        }

        item.appendChild(left);
        item.appendChild(right);
        listEl.appendChild(item);
      });
    }

    function renderSpoofTable(rows) {
      const tbody = document.getElementById("spoofBody");
      tbody.innerHTML = "";
      if (!rows || rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="4" class="empty-note">No proxy attempts blocked.</td></tr>';
        return;
      }
      rows.forEach((row) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td style="color: var(--red);"><strong>${escapeHtml(String(row.attempted_name || "Unknown"))}</strong></td><td>${escapeHtml(String(row.spoof_type || "Spoof"))}</td><td>${Number(row.liveness_score || 0).toFixed(2)}</td><td>${escapeHtml(String(row.time || ""))}</td>`;
        tbody.appendChild(tr);
      });
    }

    function renderAttendanceTable(rows) {
      const tbody = document.getElementById("attendanceBody");
      tbody.innerHTML = "";
      if (!rows || rows.length === 0) {
        tbody.innerHTML = '<tr><td colspan="3" class="empty-note">No attendance marked yet.</td></tr>';
        return;
      }
      rows.forEach((row) => {
        const tr = document.createElement("tr");
        tr.innerHTML = `<td><strong>${escapeHtml(row.name)}</strong></td><td>${escapeHtml(row.date)}</td><td>${escapeHtml(row.time)}</td>`;
        tbody.appendChild(tr);
      });
    }

    function escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text;
      return div.innerHTML;
    }

    async function refreshState() {
      const res = await fetch("/api/state");
      if (res.ok) renderState(await res.json());
    }

    function drawDetections(detections, srcW, srcH, reqStreak, enrollBbox = null, enrollLabel = "") {
      const rect = overlayCanvas.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0) return;
      overlayCanvas.width = rect.width;
      overlayCanvas.height = rect.height;
      clearOverlay();

      const scale = Math.min(rect.width / srcW, rect.height / srcH);
      const offsetX = (rect.width - srcW * scale) / 2;
      const offsetY = (rect.height - srcH * scale) / 2;

      if (enrollBbox) {
        const [x1, y1, x2, y2] = enrollBbox;
        const dx = offsetX + x1 * scale;
        const dy = offsetY + y1 * scale;
        const dw = (x2 - x1) * scale;
        const dh = (y2 - y1) * scale;
        drawBox(dx, dy, dw, dh, enrollLabel, "#22c55e");
        return;
      }

      detections.forEach((det) => {
        const [x1, y1, x2, y2] = det.bbox;
        const dx = offsetX + x1 * scale;
        const dy = offsetY + y1 * scale;
        const dw = (x2 - x1) * scale;
        const dh = (y2 - y1) * scale;

        let color = "#ef4444";
        let label = `Unknown (${Number(det.score).toFixed(2)})`;
        if (det.spoof) {
          color = "#ef4444";
          const who = det.name && !det.name.startsWith("Unknown") ? `: ${det.name}` : "";
          label = `SPOOF (${det.spoof_type || "Proxy"})${who} [L:${Number(det.liveness_score || 0).toFixed(2)}]`;
        } else if (det.name && !det.name.startsWith("Unknown")) {
          if (det.marked) {
            color = "#22c55e";
            label = `${det.name} (${Number(det.score).toFixed(2)}) [Marked]`;
          } else {
            color = "#f59e0b";
            label = `${det.name} (${Number(det.score).toFixed(2)}) [${det.streak}/${reqStreak}]`;
          }
        }
        drawBox(dx, dy, dw, dh, label, color);
      });
    }

    function drawBox(x, y, w, h, label, color) {
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = 3;
      overlayCtx.strokeRect(x, y, w, h);

      overlayCtx.font = "600 13px system-ui, sans-serif";
      const textW = overlayCtx.measureText(label).width;
      const padX = 6;
      const boxH = 22;
      const labelY = y > 26 ? y - boxH : y + 4;

      overlayCtx.fillStyle = "rgba(11, 17, 32, 0.85)";
      overlayCtx.fillRect(x, labelY, textW + padX * 2, boxH);
      overlayCtx.fillStyle = color;
      overlayCtx.fillText(label, x + padX, labelY + 15);
    }

    async function stopAllCameras() {
      loopRunning = false;
      if (serverPollTimer) {
        clearInterval(serverPollTimer);
        serverPollTimer = null;
      }
      if (mediaStream) {
        mediaStream.getTracks().forEach((t) => t.stop());
        mediaStream = null;
      }
      if (activeSource === "server") {
        serverImgEl.src = "";
        await fetch("/api/server_camera/stop", { method: "POST" });
      }
      activeSource = "none";
      fpsText.textContent = "";
      clearOverlay();
      showStage("none");
      setStatus("Camera stopped.");
    }

    async function startBrowserCamera() {
      await stopAllCameras();
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStatus("Browser camera API unavailable here — try 'Use Laptop Camera (Python)' instead.");
        return;
      }
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        videoEl.srcObject = mediaStream;
        await videoEl.play();
        activeSource = "browser";
        showStage("browser");
        setStatus("Browser camera live — Attendance active.");
        loopRunning = true;
        processBrowserLoop();
      } catch (err) {
        setStatus(`Could not open browser camera (${err.message}). Try 'Use Laptop Camera (Python)' instead.`);
      }
    }

    async function processBrowserLoop() {
      while (loopRunning && activeSource === "browser") {
        if (videoEl.videoWidth === 0 || videoEl.videoHeight === 0) {
          await new Promise((r) => setTimeout(r, 50));
          continue;
        }
        const t0 = performance.now();
        offscreenCanvas.width = videoEl.videoWidth;
        offscreenCanvas.height = videoEl.videoHeight;
        offscreenCtx.drawImage(videoEl, 0, 0);

        const blob = await new Promise((resolve) =>
          offscreenCanvas.toBlob(resolve, "image/jpeg", 0.85)
        );
        if (!blob || !loopRunning) break;

        try {
          const fd = new FormData();
          fd.append("file", blob, "frame.jpg");
          const res = await fetch("/api/attendance/frame", { method: "POST", body: fd });
          const data = await res.json();
          drawDetections(data.detections, data.frame_width, data.frame_height, data.consecutive_required);
          renderLiveScanned(data.detections || [], data.consecutive_required || 2);
          const spoofCount = (data.detections || []).filter((d) => d.spoof).length;
      renderLiveScanned(data.detections || [], data.consecutive_required || 2);
          if (data.status === "empty_db") {
            setStatus(spoofCount > 0 ? "SPOOF / PROXY blocked! Also no faces registered yet." : "No faces registered yet — click '+ Register Face' above.");
          } else if (spoofCount > 0) {
            setStatus(`PROXY BLOCKED (${spoofCount} spoof face detected) — attendance NOT marked!`);
            document.getElementById("spoofPill").textContent = `Spoofs Blocked: ${data.spoof_blocked_count || 0}`;
            renderSpoofTable(data.recent_spoofs || []);
          } else if (data.newly_marked && data.newly_marked.length > 0) {
            setStatus(`Marked attendance: ${data.newly_marked.join(", ")}`);
            renderAttendanceTable(data.attendance_rows);
            await refreshState();
          } else {
            setStatus(`Attendance active — detected ${data.detections.length} face(s).`);
          }
          const dt = Math.max(1, Math.round(performance.now() - t0));
          fpsText.textContent = `${(1000 / dt).toFixed(1)} FPS (${dt} ms)`;
        } catch (err) {
          setStatus(`Frame error: ${err.message}`);
          await new Promise((r) => setTimeout(r, 300));
        }
      }
    }

    async function startServerCamera(mode = "attendance", name = "") {
      await stopAllCameras();
      activeSource = "server";
      showStage("server");
      const srcVal = cameraSourceInput.value.trim();
      const qs = new URLSearchParams({
        mode,
        name,
        target_frames: "15",
        t: String(Date.now()),
      });
      if (srcVal) {
        qs.set("source", srcVal);
      }
      serverImgEl.src = `/api/server_camera/stream?${qs.toString()}`;
      setStatus(mode === "enroll"
        ? `Python/CCTV camera enrolling '${name}' (15 live frames)...`
        : "Python/CCTV camera live — Anti-Spoof Attendance active.");
      serverPollTimer = setInterval(refreshState, 800);
    }

    btnBrowserCam.onclick = startBrowserCamera;
    btnServerCam.onclick = () => startServerCamera("attendance");
    btnStopCam.onclick = stopAllCameras;
    btnApplySource.onclick = async () => {
      await pushSettings(true);
      setStatus(`Camera source updated.`);
    };
    btnRebootCam.onclick = async () => {
      setStatus("Sending reboot command to CCTV camera...");
      await stopAllCameras();
      const res = await fetch("/api/camera/reboot", { method: "POST" });
      const data = await res.json();
      setStatus(res.ok ? data.message : `Reboot failed: ${data.detail || "Unknown error"}`);
    };

    photoInput.onchange = async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      await stopAllCameras();
      activeSource = "photo";
      photoPreviewEl.src = URL.createObjectURL(file);
      showStage("photo");

      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/attendance/frame", { method: "POST", body: fd });
      const data = await res.json();
      photoPreviewEl.onload = () => {
        drawDetections(data.detections, data.frame_width, data.frame_height, data.consecutive_required);
      };
      if (photoPreviewEl.complete) {
        drawDetections(data.detections, data.frame_width, data.frame_height, data.consecutive_required);
      }
      const spoofCount = (data.detections || []).filter((d) => d.spoof).length;
      renderLiveScanned(data.detections || [], data.consecutive_required || 2);
      setStatus(
        spoofCount > 0
          ? `Photo analyzed: ${spoofCount} SPOOF / PROXY blocked out of ${data.detections.length} face(s)!`
          : `Photo analyzed: ${data.detections.length} face(s) detected.`
      );
      await refreshState();
      photoInput.value = "";
    };

    async function pushSettings(includeSource = false) {
      const threshold = parseFloat(thresholdSlider.value);
      const consecutive_required = parseInt(streakSlider.value, 10);
      const liveness_enabled = Boolean(livenessToggle.checked);
      const liveness_threshold = parseFloat(livenessSlider.value);
      const det_size = parseInt(detSizeSelect.value, 10);
      thresholdVal.textContent = threshold.toFixed(2);
      streakVal.textContent = String(consecutive_required);
      livenessVal.textContent = liveness_threshold.toFixed(2);
      detSizeVal.textContent =
        det_size <= 480
          ? `${det_size}px (Fast)`
          : det_size >= 1280
          ? `${det_size}px (Long Range)`
          : `${det_size}px`;
      const payload = {
        threshold,
        consecutive_required,
        liveness_enabled,
        liveness_threshold,
        det_size,
      };
      const rawSrc = cameraSourceInput.value.trim();
      if (includeSource && rawSrc) {
        payload.camera_source = rawSrc;
      }
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (res.ok && includeSource) {
        renderState(await res.json());
      }
    }

    thresholdSlider.oninput = () => pushSettings(false);
    streakSlider.oninput = () => pushSettings(false);
    livenessSlider.oninput = () => pushSettings(false);
    livenessToggle.onchange = () => pushSettings(false);
    detSizeSelect.onchange = () => pushSettings(false);

    document.getElementById("btnResetSession").onclick = async () => {
      const res = await fetch("/api/session/reset", { method: "POST" });
      if (res.ok) {
        renderState(await res.json());
        setStatus("Session reset — marked faces can be re-logged.");
      }
    };

    document.getElementById("btnClearCsv").onclick = async () => {
      const res = await fetch("/api/session/reset?clear_csv=true", { method: "POST" });
      if (res.ok) {
        renderState(await res.json());
        setStatus("Cleared attendance.csv and reset session.");
      }
    };

    refreshState();
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


REGISTER_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Register Face — Face Recognition Attendance</title>
  <style>
__BASE_CSS__
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Face Registration</h1>
        <div class="subtitle">Enroll new people via Live Camera (15 frames with Anti-Spoof) or Photo Upload</div>
      </div>
      <div class="pills">
        <span class="pill accent">Model: buffalo_sc + Anti-Spoof</span>
        <span class="pill" id="enrolledPill">Registered: 0</span>
        <span class="pill red" id="spoofPill">Spoofs Blocked: 0</span>
      </div>
    </header>

    <nav class="nav-tabs">
      <a class="nav-tab" href="/">Live Attendance</a>
      <a class="nav-tab" href="/multi">Multi-Camera Grid</a>
      <a class="nav-tab" href="/teacher-dashboard">Teacher Dashboard</a>
      <a class="nav-tab" href="/students">Students Directory</a>
      <a class="nav-tab active" href="/register">+ Register Face</a>
    </nav>

    <div class="layout">
      <section class="card">
        <h2>
          <span>Student Registration &amp; 4-Angle Face Capture</span>
          <span class="empty-note">Saved to students_db.json &amp; embeddings.pkl</span>
        </h2>

        <div class="enroll-row" style="display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap:10px; margin-bottom:12px;">
          <input type="text" id="enrollName" placeholder="Full Name * (e.g., Rahul Jamana)" />
          <input type="text" id="enrollRoll" placeholder="Roll Number (e.g., 21CSE045)" />
          <input type="date" id="enrollDob" title="Date of Birth" min="1950-01-01" style="cursor:pointer;" onkeydown="if(event.key!=='Tab')event.preventDefault();" onpaste="return false;" onclick="if(this.showPicker)this.showPicker();" />
          <input type="text" id="enrollHostel" placeholder="Hostel Name (e.g., Hostel A / Day Scholar)" />
          <select id="enrollBranch" style="padding:10px 12px; border-radius:8px; border:1px solid var(--border); background:#090e1a; color:var(--text);">
            <option value="">Select Branch</option>
            <option value="Aeronautical Engineering">Aeronautical Engineering</option>
            <option value="Aircraft Maintenance Engineering">Aircraft Maintenance Engineering</option>
            <option value="Agriculture Engineering">Agriculture Engineering</option>
            <option value="Food Engineering">Food Engineering</option>
            <option value="Civil Engineering">Civil Engineering</option>
            <option value="Civil and Environmental Engineering">Civil and Environmental Engineering</option>
            <option value="Computer Science Engineering">Computer Science Engineering</option>
            <option value="CSE (Data Science)">CSE (Data Science)</option>
            <option value="Electrical Engineering">Electrical Engineering</option>
            <option value="Electrical and Computer Engineering">Electrical and Computer Engineering</option>
            <option value="Mechanical Engineering">Mechanical Engineering</option>
            <option value="Mechanical Mechatronics Engineering">Mechanical Mechatronics Engineering</option>
            <option value="Other">Other</option>
          </select>
          <select id="enrollCourse" style="padding:10px 12px; border-radius:8px; border:1px solid var(--border); background:#090e1a; color:var(--text);">
            <option value="">Select Course</option>
            <option value="B.Tech">B.Tech</option>
            <option value="MBA">MBA</option>
            <option value="Diploma">Diploma</option>
          </select>
        </div>

        <div id="anglePromptBanner" style="display:none; padding:10px 14px; border-radius:10px; margin-bottom:10px; border:1px solid rgba(59,130,246,0.55); background:rgba(59,130,246,0.12); font-weight:700; color:#93c5fd;">
          Step 1/4: Look Straight at Camera
        </div>

        <div class="toolbar">
          <button id="btnEnrollBrowser" class="btn-green">Start 4-Angle Capture (12 Frames)</button>
          <button id="btnEnrollServer" class="btn-primary">Register via Python / CCTV (12 Frames)</button>
          <label class="file-btn">
            Register from Photo
            <input type="file" id="enrollPhotoInput" accept="image/*" hidden />
          </label>
          <button id="btnStopCam" class="btn-danger" disabled>Stop / Cancel</button>
        </div>

        <div class="source-row">
          <input type="text" id="cameraSourceInput" placeholder="Python/CCTV source: 0 or rtsp://user:pass@192.168.1.50:554/Streaming/Channels/101" value="0" />
          <button id="btnApplySource" type="button">Set Source</button>
        </div>

        <div class="stage-wrap">
          <div class="placeholder" id="stagePlaceholder">
            <strong>Ready to Register</strong>
            Enter a name above, then click <b>Register via Browser Camera</b>, <b>Register via Python / CCTV</b>, or choose <b>Register from Photo</b>.
          </div>
          <video id="webcamVideo" autoplay playsinline muted></video>
          <img id="serverImg" alt="Server Registration Feed" />
          <img id="photoPreview" alt="Uploaded Registration Photo" />
          <canvas id="overlayCanvas"></canvas>
        </div>

        <div class="progress-track" id="enrollProgressTrack">
          <div class="progress-fill" id="enrollProgressFill"></div>
        </div>

        <div class="status-bar">
          <span id="statusText">Enter a name and choose a registration method.</span>
          <span id="fpsText" style="color: var(--muted); font-size: 0.8rem;"></span>
        </div>
      </section>

      <aside class="side-stack">
        <section class="card">
          <h2>Registration Guidelines</h2>
          <ul class="tips-list">
            <li><strong>Live Camera (15 Frames):</strong> Averages 15 live frames for stronger accuracy across angles and lighting.</li>
            <li><strong>Anti-Spoof Protection:</strong> Mobile-phone screens and printed photos are automatically blocked during live camera registration.</li>
            <li><strong>Photo Upload:</strong> Use a clear, front-facing photo (e.g. employee/student ID headshot).</li>
            <li><strong>Update Existing Person:</strong> Click any registered name below to pre-fill and re-register their face.</li>
          </ul>
        </section>

        <section class="card">
          <h2>
            <span>Registered Profiles</span>
            <a href="/" class="btn-link" style="padding: 4px 10px; font-size: 0.78rem;">Go to Attendance &rarr;</a>
          </h2>
          <div class="badge-list" id="enrolledList">
            <span class="empty-note">No faces registered yet.</span>
          </div>
        </section>
      </aside>
    </div>
  </div>

  <script>
    const videoEl = document.getElementById("webcamVideo");
    const serverImgEl = document.getElementById("serverImg");
    const photoPreviewEl = document.getElementById("photoPreview");
    const overlayCanvas = document.getElementById("overlayCanvas");
    const overlayCtx = overlayCanvas.getContext("2d");
    const placeholderEl = document.getElementById("stagePlaceholder");
    const offscreenCanvas = document.createElement("canvas");
    const offscreenCtx = offscreenCanvas.getContext("2d");

    const enrollNameInput = document.getElementById("enrollName");
    const enrollRollInput = document.getElementById("enrollRoll");
    const enrollDobInput = document.getElementById("enrollDob");
    const enrollHostelInput = document.getElementById("enrollHostel");
    const enrollBranchInput = document.getElementById("enrollBranch");
    const enrollCourseInput = document.getElementById("enrollCourse");
    const anglePromptBanner = document.getElementById("anglePromptBanner");

    function appendStudentMeta(fd) {
      fd.append("roll_number", enrollRollInput ? enrollRollInput.value.trim() : "");
      fd.append("dob", enrollDobInput ? enrollDobInput.value.trim() : "");
      fd.append("hostel_name", enrollHostelInput ? enrollHostelInput.value.trim() : "");
      fd.append("branch", enrollBranchInput ? enrollBranchInput.value.trim() : "");
      fd.append("course", enrollCourseInput ? enrollCourseInput.value.trim() : "");
    }

    function angleGuidanceForCount(captured) {
      if (captured < 3) return "Step 1/4: Look Straight at Camera";
      if (captured < 6) return "Step 2/4: Turn Head Slightly Left";
      if (captured < 9) return "Step 3/4: Turn Head Slightly Right";
      return "Step 4/4: Tilt Slightly Down (Classroom Walk Angle)";
    }
    const btnEnrollBrowser = document.getElementById("btnEnrollBrowser");
    const btnEnrollServer = document.getElementById("btnEnrollServer");
    const enrollPhotoInput = document.getElementById("enrollPhotoInput");
    const btnStopCam = document.getElementById("btnStopCam");
    const cameraSourceInput = document.getElementById("cameraSourceInput");
    const btnApplySource = document.getElementById("btnApplySource");
    const btnRebootCam = document.getElementById("btnRebootCam");
    const detSizeSelect = document.getElementById("detSizeSelect");
    const detSizeVal = document.getElementById("detSizeVal");
    const enrollProgressTrack = document.getElementById("enrollProgressTrack");
    const enrollProgressFill = document.getElementById("enrollProgressFill");
    const statusText = document.getElementById("statusText");
    const fpsText = document.getElementById("fpsText");

    let activeSource = "none";
    let mediaStream = null;
    let loopRunning = false;
    let serverPollTimer = null;
    let settingsSnapshot = {
      threshold: 0.40,
      consecutive_required: 3,
      liveness_enabled: true,
      liveness_threshold: 0.45,
    };

    function setStatus(msg) {
      statusText.textContent = msg;
    }

    function clearOverlay() {
      overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    function showStage(kind) {
      placeholderEl.style.display = kind === "none" ? "block" : "none";
      videoEl.style.display = kind === "browser" ? "block" : "none";
      serverImgEl.style.display = kind === "server" ? "block" : "none";
      photoPreviewEl.style.display = kind === "photo" ? "block" : "none";
      btnStopCam.disabled = kind === "none" || kind === "photo";
      if (kind === "server") {
        btnEnrollServer.classList.remove("btn-primary");
        btnEnrollServer.classList.add("btn-green");
        btnEnrollBrowser.classList.remove("btn-green");
      } else {
        btnEnrollServer.classList.remove("btn-green");
        btnEnrollServer.classList.add("btn-primary");
        btnEnrollBrowser.classList.add("btn-green");
      }
    }

    function drawBox(x, y, w, h, label, color) {
      overlayCtx.strokeStyle = color;
      overlayCtx.lineWidth = 3;
      overlayCtx.strokeRect(x, y, w, h);
      overlayCtx.font = "600 13px system-ui, sans-serif";
      const textW = overlayCtx.measureText(label).width;
      const padX = 6;
      const boxH = 22;
      const labelY = y > 26 ? y - boxH : y + 4;
      overlayCtx.fillStyle = "rgba(11, 17, 32, 0.85)";
      overlayCtx.fillRect(x, labelY, textW + padX * 2, boxH);
      overlayCtx.fillStyle = color;
      overlayCtx.fillText(label, x + padX, labelY + 15);
    }

    function drawEnrollBox(bbox, srcW, srcH, label, color = "#22c55e") {
      const rect = overlayCanvas.getBoundingClientRect();
      if (rect.width === 0 || rect.height === 0 || !bbox) return;
      overlayCanvas.width = rect.width;
      overlayCanvas.height = rect.height;
      clearOverlay();
      const scale = Math.min(rect.width / srcW, rect.height / srcH);
      const offsetX = (rect.width - srcW * scale) / 2;
      const offsetY = (rect.height - srcH * scale) / 2;
      const [x1, y1, x2, y2] = bbox;
      drawBox(offsetX + x1 * scale, offsetY + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale, label, color);
    }

    function renderState(data) {
      settingsSnapshot = {
        threshold: data.threshold,
        consecutive_required: data.consecutive_required,
        liveness_enabled: data.liveness_enabled,
        liveness_threshold: data.liveness_threshold,
      };
      document.getElementById("enrolledPill").textContent = `Registered: ${data.enrolled.length}`;
      document.getElementById("spoofPill").textContent = `Spoofs Blocked: ${data.spoof_blocked_count || 0}`;
      if (data.camera_source !== undefined && document.activeElement !== cameraSourceInput) {
        cameraSourceInput.value = String(data.camera_source);
      }

      const listEl = document.getElementById("enrolledList");
      listEl.innerHTML = "";
      if (data.enrolled.length === 0) {
        listEl.innerHTML = '<span class="empty-note">No faces registered yet.</span>';
        return;
      }
      data.enrolled.forEach((name) => {
        const badge = document.createElement("span");
        badge.className = "profile-badge";
        const label = document.createElement("span");
        label.textContent = name;
        label.style.cursor = "pointer";
        label.title = `Click to update ${name}`;
        label.onclick = () => {
          enrollNameInput.value = name;
          enrollNameInput.focus();
        };
        const delBtn = document.createElement("button");
        delBtn.textContent = "×";
        delBtn.title = `Remove ${name}`;
        delBtn.onclick = async () => {
          const res = await fetch(`/api/enrolled/${encodeURIComponent(name)}`, { method: "DELETE" });
          if (res.ok) renderState(await res.json());
        };
        badge.appendChild(label);
        badge.appendChild(delBtn);
        listEl.appendChild(badge);
      });
    }

    async function refreshState() {
      const res = await fetch("/api/state");
      if (res.ok) renderState(await res.json());
    }

    async function stopRegistration(cancelled = false) {
      loopRunning = false;
      enrollProgressTrack.style.display = "none";
      if (serverPollTimer) {
        clearInterval(serverPollTimer);
        serverPollTimer = null;
      }
      if (mediaStream) {
        mediaStream.getTracks().forEach((t) => t.stop());
        mediaStream = null;
      }
      if (activeSource === "server") {
        serverImgEl.src = "";
        await fetch("/api/server_camera/stop", { method: "POST" });
      }
      if (cancelled) {
        await fetch("/api/enroll/cancel", { method: "POST" });
      }
      activeSource = "none";
      fpsText.textContent = "";
      clearOverlay();
      showStage("none");
    }

    btnStopCam.onclick = async () => {
      await stopRegistration(true);
      setStatus("Registration cancelled.");
    };

    btnApplySource.onclick = async () => {
      const rawSrc = cameraSourceInput.value.trim();
      if (!rawSrc) return;
      const res = await fetch("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...settingsSnapshot, camera_source: rawSrc }),
      });
      if (res.ok) {
        renderState(await res.json());
        setStatus("Camera source updated.");
      }
    };

    btnEnrollBrowser.onclick = async () => {
      const name = enrollNameInput.value.trim();
      if (!name) {
        setStatus("Please enter a person's name first.");
        enrollNameInput.focus();
        return;
      }
      await stopRegistration(true);
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setStatus("Browser camera unavailable — try 'Register via Python / CCTV' or 'Register from Photo'.");
        return;
      }
      try {
        mediaStream = await navigator.mediaDevices.getUserMedia({
          video: { width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        videoEl.srcObject = mediaStream;
        await videoEl.play();
        activeSource = "browser";
        showStage("browser");
        enrollProgressFill.style.width = "0%";
        enrollProgressTrack.style.display = "block";
        if (anglePromptBanner) {
          anglePromptBanner.style.display = "block";
          anglePromptBanner.textContent = angleGuidanceForCount(0);
        }
        loopRunning = true;
        setStatus(`Capturing 12 fast multi-angle frames for '${name}'...`);

        let isFirst = true;
        const target = 8;
        while (loopRunning && activeSource === "browser") {
          if (videoEl.videoWidth === 0 || videoEl.videoHeight === 0) {
            await new Promise((r) => setTimeout(r, 50));
            continue;
          }
          const t0 = performance.now();
          offscreenCanvas.width = videoEl.videoWidth;
          offscreenCanvas.height = videoEl.videoHeight;
          offscreenCtx.drawImage(videoEl, 0, 0);
          const blob = await new Promise((resolve) => offscreenCanvas.toBlob(resolve, "image/jpeg", 0.85));
          if (!blob || !loopRunning) break;

          const fd = new FormData();
          fd.append("name", name);
          fd.append("target_frames", String(target));
          fd.append("reset", isFirst ? "true" : "false");
          fd.append("check_liveness", "true");
          appendStudentMeta(fd);
          fd.append("file", blob, "frame.jpg");
          isFirst = false;

          const res = await fetch("/api/enroll/frame", { method: "POST", body: fd });
          const data = await res.json();
          const pct = Math.round((data.captured / data.target) * 100);
          enrollProgressFill.style.width = `${pct}%`;
          if (anglePromptBanner) {
            anglePromptBanner.textContent = data.status === "complete"
              ? `Done! Saved ${data.name} (4 angles + portrait + profile)`
              : angleGuidanceForCount(data.captured || 0);
          }

          if (data.status === "no_face") {
            clearOverlay();
            setStatus(`Registering ${data.name} (${data.captured}/${data.target}) — keep face visible.`);
          } else if (data.status === "multiple_faces") {
            clearOverlay();
            setStatus(data.detail || "Multiple faces detected — only 1 person allowed in frame!");
          } else if (data.status === "too_far") {
            drawEnrollBox(data.bbox, data.frame_width, data.frame_height, "MOVE CLOSER", "#f59e0b");
            setStatus(data.detail || "Move closer to the camera.");
          } else if (data.status === "already_registered") {
            drawEnrollBox(data.bbox, data.frame_width, data.frame_height, "ALREADY REGISTERED", "#ef4444");
            setStatus(data.detail || "Already registered! Double registration is not allowed.");
            await stopRegistration(true);
            break;
          } else if (data.status === "spoof_detected") {
            drawEnrollBox(data.bbox, data.frame_width, data.frame_height, `SPOOF BLOCKED (${data.spoof_type})`, "#ef4444");
            setStatus(`Proxy/spoof blocked (${data.spoof_type}, live=${Number(data.liveness_score).toFixed(2)}) — use a real live face!`);
            await refreshState();
          } else if (data.status === "capturing") {
            const stepText = angleGuidanceForCount(data.captured || 0);
            drawEnrollBox(data.bbox, data.frame_width, data.frame_height, `${stepText} (${data.captured}/${data.target})`, "#22c55e");
            setStatus(`${stepText} — captured ${data.captured}/${data.target}...`);
          } else if (data.status === "complete") {
            drawEnrollBox(data.bbox, data.frame_width, data.frame_height, `Registered ${data.name}!`, "#22c55e");
            setStatus(`Registration complete for '${data.name}'!`);
            await refreshState();
            setTimeout(() => stopRegistration(false), 900);
            break;
          }
          const dt = Math.max(1, Math.round(performance.now() - t0));
          fpsText.textContent = `${(1000 / dt).toFixed(1)} FPS (${dt} ms)`;
        }
      } catch (err) {
        setStatus(`Could not open browser camera (${err.message}).`);
      }
    };

    btnEnrollServer.onclick = async () => {
      const name = enrollNameInput.value.trim();
      if (!name) {
        setStatus("Please enter a person's name first.");
        enrollNameInput.focus();
        return;
      }
      await stopRegistration(true);
      activeSource = "server";
      showStage("server");
      const srcVal = cameraSourceInput.value.trim();
      const qs = new URLSearchParams({
        mode: "enroll",
        name,
        target_frames: "15",
        t: String(Date.now()),
      });
      if (srcVal) {
        qs.set("source", srcVal);
      }
      serverImgEl.src = `/api/server_camera/stream?${qs.toString()}`;
      setStatus(`Python/CCTV camera registering '${name}' (15 live frames, anti-spoof active)...`);
      serverPollTimer = setInterval(refreshState, 800);
    };

    enrollPhotoInput.onchange = async (e) => {
      const file = e.target.files[0];
      const name = enrollNameInput.value.trim();
      if (!file) return;
      if (!name) {
        setStatus("Enter a person's name first before choosing a photo.");
        enrollPhotoInput.value = "";
        enrollNameInput.focus();
        return;
      }
      await stopRegistration(true);
      activeSource = "photo";
      photoPreviewEl.src = URL.createObjectURL(file);
      showStage("photo");

      const fd = new FormData();
      fd.append("name", name);
      fd.append("target_frames", "1");
      fd.append("reset", "true");
      fd.append("check_liveness", "false");
      appendStudentMeta(fd);
      fd.append("file", file);
      const res = await fetch("/api/enroll/frame", { method: "POST", body: fd });
      const data = await res.json();
      if (data.status === "already_registered") {
        setStatus(data.detail || "Already registered! Double registration is not allowed.");
      } else if (data.status === "complete") {
        const showBox = () => drawEnrollBox(data.bbox, data.frame_width, data.frame_height, `Registered ${data.name}`);
        photoPreviewEl.onload = showBox;
        if (photoPreviewEl.complete) showBox();
        setStatus(`Registered '${data.name}' from uploaded photo!`);
        await refreshState();
      } else {
        setStatus(`No face detected in uploaded photo for '${name}'.`);
      }
      enrollPhotoInput.value = "";
    };

    refreshState();
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


MULTI_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Multi-Camera Classroom Grid - Face Attendance</title>
  <style>
__BASE_CSS__
    .multi-toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      margin-bottom: 14px;
    }
    .multi-toolbar input {
      padding: 9px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #090e1a;
      color: var(--text);
      font-size: 0.9rem;
    }
    .cam-grid {
      display: grid;
      gap: 14px;
      grid-template-columns: repeat(2, minmax(0, 1fr));
    }
    .cam-grid.cols-1 { grid-template-columns: 1fr; }
    .cam-grid.cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .cam-grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    @media (max-width: 900px) {
      .cam-grid.cols-2, .cam-grid.cols-3 { grid-template-columns: 1fr; }
    }
    .cam-tile {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow: hidden;
      display: flex;
      flex-direction: column;
    }
    .cam-tile:fullscreen {
      border-radius: 0;
      background: #000;
      width: 100vw;
      height: 100vh;
    }
    .cam-tile:fullscreen .cam-video-wrap {
      flex: 1;
      aspect-ratio: auto;
      height: calc(100vh - 46px);
    }
    .cam-tile-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      padding: 8px 12px;
      background: #0b1220;
      border-bottom: 1px solid var(--border);
      font-size: 0.86rem;
    }
    .cam-tile-title {
      display: flex;
      align-items: center;
      gap: 8px;
      font-weight: 700;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .dot {
      width: 8px;
      height: 8px;
      border-radius: 999px;
      background: #64748b;
      flex-shrink: 0;
    }
    .dot.live { background: var(--green); box-shadow: 0 0 8px rgba(34, 197, 94, 0.8); }
    .cam-tile-actions {
      display: flex;
      gap: 6px;
      flex-shrink: 0;
    }
    .cam-tile-actions button {
      padding: 4px 9px;
      font-size: 0.78rem;
      border-radius: 6px;
    }
    .cam-video-wrap {
      position: relative;
      width: 100%;
      aspect-ratio: 16 / 9;
      background: #050811;
      display: flex;
      align-items: center;
      justify-content: center;
      cursor: pointer;
    }
    .cam-video-wrap img {
      width: 100%;
      height: 100%;
      object-fit: contain;
      display: none;
    }
    .cam-empty {
      color: var(--muted);
      font-size: 0.84rem;
      text-align: center;
      padding: 16px;
    }
    .live-strip {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 10px;
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Multi-Camera Classroom Grid</h1>
        <div class="subtitle">Monitor multiple classroom CCTV cameras at once · Double-click or click ⛶ for Fullscreen</div>
      </div>
      <div class="pills">
        <span class="pill accent" id="modelPill">Model: buffalo_sc</span>
        <span class="pill" id="enrolledPill">Enrolled: 0</span>
        <span class="pill green" id="markedPill">Marked: 0</span>
        <span class="pill red" id="spoofPill">Spoofs Blocked: 0</span>
      </div>
    </header>

    <nav class="nav-tabs">
      <a class="nav-tab" href="/">Live Attendance</a>
      <a class="nav-tab active" href="/multi">Multi-Camera Grid</a>
      <a class="nav-tab" href="/teacher-dashboard">Teacher Dashboard</a>
      <a class="nav-tab" href="/students">Students Directory</a>
      <a class="nav-tab" href="/register">+ Register Face</a>
    </nav>

    <section class="card" style="margin-bottom: 14px;">
      <div class="multi-toolbar">
        <input type="text" id="camNameInput" placeholder="Classroom name (e.g., D7 - Room 101)" style="width: 220px;" />
        <input type="text" id="camSourceInput" placeholder="rtsp://admin:Pass%23123@192.168.1.64:554/Streaming/Channels/101" style="flex: 1; min-width: 260px;" />
        <button class="btn-primary" id="btnAddCam" type="button">+ Add Camera</button>
        <select id="showCountSelect" style="padding: 9px 10px; border-radius: 8px; border: 1px solid var(--border); background: #090e1a; color: var(--text);">
          <option value="all" selected>Show: All Cameras</option>
          <option value="1">Show: 1 Camera</option>
          <option value="2">Show: 2 Cameras</option>
          <option value="4">Show: 4 Cameras</option>
          <option value="6">Show: 6 Cameras</option>
          <option value="8">Show: 8 Cameras</option>
        </select>
        <select id="layoutSelect" style="padding: 9px 10px; border-radius: 8px; border: 1px solid var(--border); background: #090e1a; color: var(--text);">
          <option value="auto" selected>Auto Grid</option>
          <option value="1">1×1 Single</option>
          <option value="2">2×2 (4 Screens)</option>
          <option value="3">3×3 (9 Screens)</option>
        </select>
        <button class="btn-green" id="btnStartAll" type="button">Start All</button>
        <button class="btn-danger" id="btnStopAll" type="button">Stop All</button>
      </div>
      <div style="display:flex; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px;">
        <span style="font-size:0.84rem; color:var(--muted);">Select Cameras:</span>
        <div class="live-strip" id="camPickerBar" style="margin-top:0;"></div>
      </div>
      <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
        <span style="font-size:0.84rem; color:var(--muted);">Live Scanned Now:</span>
        <div class="live-strip" id="multiLiveStrip" style="margin-top:0;">
          <span class="empty-note">Waiting for faces...</span>
        </div>
      </div>
    </section>

    <div class="cam-grid cols-2" id="camGrid"></div>
  </div>

  <script>
    const camGrid = document.getElementById("camGrid");
    const camNameInput = document.getElementById("camNameInput");
    const camSourceInput = document.getElementById("camSourceInput");
    const layoutSelect = document.getElementById("layoutSelect");
    const showCountSelect = document.getElementById("showCountSelect");
    const camPickerBar = document.getElementById("camPickerBar");
    let savedCameras = [];
    const runningSet = new Set();
    let selectedIds = null;

    function syncSelectedIds(cameras) {
      const validIds = new Set(cameras.map((c) => c.id));
      if (selectedIds === null) {
        try {
          const raw = localStorage.getItem("multi_selected_cam_ids");
          if (raw) {
            const parsed = JSON.parse(raw);
            if (Array.isArray(parsed)) {
              selectedIds = new Set(parsed.filter((id) => validIds.has(id)));
            }
          }
        } catch (_) {}
      }
      if (selectedIds === null) {
        selectedIds = new Set(cameras.map((c) => c.id));
      } else {
        selectedIds = new Set([...selectedIds].filter((id) => validIds.has(id)));
      }
      try {
        localStorage.setItem("multi_selected_cam_ids", JSON.stringify([...selectedIds]));
      } catch (_) {}
    }

    function renderCameraPicker() {
      if (!camPickerBar) return;
      camPickerBar.innerHTML = "";
      if (savedCameras.length === 0) {
        camPickerBar.innerHTML = '<span class="empty-note">No saved cameras.</span>';
        return;
      }
      const allBtn = document.createElement("button");
      allBtn.type = "button";
      allBtn.textContent = "All";
      allBtn.style.cssText = "padding:4px 10px; font-size:0.78rem; border-radius:999px;";
      allBtn.className = selectedIds.size === savedCameras.length ? "btn-primary" : "";
      allBtn.onclick = () => {
        selectedIds = new Set(savedCameras.map((c) => c.id));
        showCountSelect.value = "all";
        renderGrid(savedCameras);
      };
      camPickerBar.appendChild(allBtn);

      savedCameras.forEach((cam) => {
        const isOn = selectedIds.has(cam.id);
        const chip = document.createElement("button");
        chip.type = "button";
        chip.style.cssText = "padding:4px 10px; font-size:0.78rem; border-radius:999px;";
        chip.className = isOn ? (runningSet.has(cam.id) ? "btn-green" : "btn-primary") : "";
        chip.style.opacity = isOn ? "1" : "0.6";
        chip.textContent = (isOn ? "✓ " : "") + cam.name;
        chip.onclick = async () => {
          if (selectedIds.has(cam.id)) {
            selectedIds.delete(cam.id);
            await stopTile(cam.id);
          } else {
            selectedIds.add(cam.id);
          }
          renderGrid(savedCameras);
        };
        camPickerBar.appendChild(chip);
      });
    }

    function getVisibleCameras() {
      return savedCameras.filter((cam) => selectedIds && selectedIds.has(cam.id));
    }

    function applyGridLayout() {
      const val = layoutSelect.value;
      camGrid.classList.remove("cols-1", "cols-2", "cols-3");
      if (val === "1") {
        camGrid.classList.add("cols-1");
      } else if (val === "2") {
        camGrid.classList.add("cols-2");
      } else if (val === "3") {
        camGrid.classList.add("cols-3");
      } else {
        const n = getVisibleCameras().length;
        camGrid.classList.add(n <= 1 ? "cols-1" : n <= 4 ? "cols-2" : "cols-3");
      }
    }

    function toggleTileFullscreen(tile) {
      if (document.fullscreenElement === tile) {
        document.exitFullscreen().catch(() => {});
      } else if (tile.requestFullscreen) {
        tile.requestFullscreen().catch(() => {});
      }
    }

    function updateTileButtons(tile, isLive) {
      if (!tile) return;
      const startBtn = tile.querySelector(".btn-start");
      const stopBtn = tile.querySelector(".btn-stop");
      if (startBtn) startBtn.style.display = isLive ? "none" : "inline-block";
      if (stopBtn) stopBtn.style.display = isLive ? "inline-block" : "none";
    }

    function startTile(camId) {
      const tile = document.getElementById(`tile-${camId}`);
      if (!tile) return;
      const img = tile.querySelector("img");
      const empty = tile.querySelector(".cam-empty");
      const dot = tile.querySelector(".dot");
      img.src = `/api/multi_camera/stream/${encodeURIComponent(camId)}?ts=${Date.now()}`;
      img.style.display = "block";
      if (empty) empty.style.display = "none";
      if (dot) dot.classList.add("live");
      runningSet.add(camId);
      updateTileButtons(tile, true);
    }

    async function stopTile(camId) {
      runningSet.delete(camId);
      const tile = document.getElementById(`tile-${camId}`);
      if (tile) {
        const img = tile.querySelector("img");
        const empty = tile.querySelector(".cam-empty");
        const dot = tile.querySelector(".dot");
        img.src = "";
        img.style.display = "none";
        if (empty) empty.style.display = "block";
        if (dot) dot.classList.remove("live");
        updateTileButtons(tile, false);
      }
      await fetch(`/api/multi_camera/stop/${encodeURIComponent(camId)}`, { method: "POST" });
    }

    function renderGrid(cameras) {
      savedCameras = cameras || [];
      syncSelectedIds(savedCameras);
      renderCameraPicker();
      applyGridLayout();
      camGrid.innerHTML = "";
      const visibleCameras = getVisibleCameras();
      if (savedCameras.length === 0) {
        camGrid.innerHTML = '<section class="card" style="grid-column: 1 / -1; text-align:center; padding:32px; color:var(--muted);">No classroom cameras added yet. Add cameras above and click <b>Start All</b>.</section>';
        return;
      }
      if (visibleCameras.length === 0) {
        camGrid.innerHTML = '<section class="card" style="grid-column: 1 / -1; text-align:center; padding:32px; color:var(--muted);">All cameras are currently hidden. Click any camera pill under <b>Select Cameras</b> above (or click <b>All</b>) to show them again.</section>';
        return;
      }

      visibleCameras.forEach((cam) => {
        const tile = document.createElement("div");
        tile.className = "cam-tile";
        tile.id = `tile-${cam.id}`;

        const head = document.createElement("div");
        head.className = "cam-tile-head";

        const title = document.createElement("div");
        title.className = "cam-tile-title";
        const dot = document.createElement("span");
        dot.className = "dot" + (runningSet.has(cam.id) ? " live" : "");
        const nameSpan = document.createElement("span");
        nameSpan.textContent = cam.name;
        nameSpan.title = cam.source;
        title.appendChild(dot);
        title.appendChild(nameSpan);

        const actions = document.createElement("div");
        actions.className = "cam-tile-actions";

        const isLive = runningSet.has(cam.id);
        const btnStart = document.createElement("button");
        btnStart.className = "btn-green btn-start";
        btnStart.textContent = "Start";
        btnStart.style.display = isLive ? "none" : "inline-block";
        btnStart.onclick = () => startTile(cam.id);

        const btnStop = document.createElement("button");
        btnStop.className = "btn-danger btn-stop";
        btnStop.textContent = "Stop";
        btnStop.style.display = isLive ? "inline-block" : "none";
        btnStop.onclick = () => stopTile(cam.id);

        const btnFs = document.createElement("button");
        btnFs.className = "btn-primary";
        btnFs.textContent = "⛶ Fullscreen";
        btnFs.onclick = () => toggleTileFullscreen(tile);

        const btnHide = document.createElement("button");
        btnHide.textContent = "×";
        btnHide.title = "Hide from screen (keeps camera saved)";
        btnHide.onclick = async () => {
          selectedIds.delete(cam.id);
          await stopTile(cam.id);
          renderGrid(savedCameras);
        };

        const btnDel = document.createElement("button");
        btnDel.className = "btn-danger";
        btnDel.textContent = "🗑";
        btnDel.title = "Delete camera permanently";
        btnDel.onclick = async () => {
          if (!confirm(`Permanently delete '${cam.name}'?`)) return;
          runningSet.delete(cam.id);
          selectedIds.delete(cam.id);
          const res = await fetch(`/api/cameras/${encodeURIComponent(cam.id)}`, { method: "DELETE" });
          if (res.ok) {
            const d = await res.json();
            renderGrid(d.cameras || []);
          }
        };

        actions.appendChild(btnStart);
        actions.appendChild(btnStop);
        actions.appendChild(btnFs);
        actions.appendChild(btnHide);
        actions.appendChild(btnDel);
        head.appendChild(title);
        head.appendChild(actions);

        const wrap = document.createElement("div");
        wrap.className = "cam-video-wrap";
        wrap.ondblclick = () => toggleTileFullscreen(tile);

        const empty = document.createElement("div");
        empty.className = "cam-empty";
        empty.innerHTML = `<strong>${cam.name}</strong><br><span style="font-size:0.75rem;">Click Start (or Start All) · Double-click for Fullscreen</span>`;

        const img = document.createElement("img");
        img.alt = cam.name;
        if (runningSet.has(cam.id)) {
          img.src = `/api/multi_camera/stream/${encodeURIComponent(cam.id)}?ts=${Date.now()}`;
          img.style.display = "block";
          empty.style.display = "none";
        }

        wrap.appendChild(empty);
        wrap.appendChild(img);
        tile.appendChild(head);
        tile.appendChild(wrap);
        camGrid.appendChild(tile);
      });
    }

    async function loadCameras() {
      const res = await fetch("/api/cameras");
      if (res.ok) {
        const d = await res.json();
        if (selectedIds && d.camera_id) selectedIds.add(d.camera_id);
        renderGrid(d.cameras || []);
      }
    }

    async function refreshState() {
      const res = await fetch("/api/state");
      if (!res.ok) return;
      const data = await res.json();
      document.getElementById("enrolledPill").textContent = `Enrolled: ${data.enrolled.length}`;
      document.getElementById("markedPill").textContent = `Marked: ${data.session_logged.length}`;
      document.getElementById("spoofPill").textContent = `Spoofs Blocked: ${data.spoof_blocked_count || 0}`;
      if (data.device) {
        document.getElementById("modelPill").textContent = `Model: ${data.model_pack} (${data.device} · ${data.det_size || 640}px)`;
      }
      const strip = document.getElementById("multiLiveStrip");
      const dets = data.live_detections || [];
      strip.innerHTML = "";
      if (dets.length === 0) {
        strip.innerHTML = '<span class="empty-note">Waiting for faces...</span>';
      } else {
        dets.forEach((d) => {
          const badge = document.createElement("span");
          badge.className = "profile-badge" + (d.marked ? " marked" : "");
          if (d.spoof) badge.style.borderColor = "rgba(239,68,68,0.6)";
          badge.textContent = d.spoof
            ? `SPOOF: ${d.name}`
            : d.marked
            ? `${d.name} ✓`
            : `${d.name} (${Math.round((d.score || 0) * 100)}%)`;
          strip.appendChild(badge);
        });
      }
    }

    document.getElementById("btnAddCam").onclick = async () => {
      const name = camNameInput.value.trim();
      const source = camSourceInput.value.trim();
      if (!name || !source) return;
      const res = await fetch("/api/cameras", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name, source }),
      });
      if (res.ok) {
        camNameInput.value = "";
        camSourceInput.value = "";
        const d = await res.json();
        if (selectedIds && d.camera_id) selectedIds.add(d.camera_id);
        renderGrid(d.cameras || []);
      }
    };

    document.getElementById("btnStartAll").onclick = () => {
      getVisibleCameras().forEach((cam) => startTile(cam.id));
    };

    document.getElementById("btnStopAll").onclick = async () => {
      savedCameras.forEach((cam) => {
        runningSet.delete(cam.id);
        const tile = document.getElementById(`tile-${cam.id}`);
        if (tile) {
          const img = tile.querySelector("img");
          const empty = tile.querySelector(".cam-empty");
          const dot = tile.querySelector(".dot");
          img.src = "";
          img.style.display = "none";
          if (empty) empty.style.display = "block";
          if (dot) dot.classList.remove("live");
          updateTileButtons(tile, false);
        }
      });
      await fetch("/api/multi_camera/stop_all", { method: "POST" });
    };

    layoutSelect.onchange = applyGridLayout;
    showCountSelect.onchange = () => {
      const cnt = showCountSelect.value;
      const list = cnt === "all" ? savedCameras : savedCameras.slice(0, parseInt(cnt, 10) || savedCameras.length);
      const nextSet = new Set(list.map((c) => c.id));
      savedCameras.forEach((c) => {
        if (!nextSet.has(c.id) && runningSet.has(c.id)) stopTile(c.id);
      });
      selectedIds = nextSet;
      renderGrid(savedCameras);
    };

    loadCameras();
    refreshState();
    setInterval(refreshState, 1000);
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


TEACHER_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Teacher Attendance Dashboard</title>
  <style>
__BASE_CSS__
    .teacher-wrap {
      max-width: 780px;
      margin: 0 auto;
    }
    .room-row {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      align-items: center;
      margin-bottom: 16px;
    }
    .room-row select {
      flex: 1;
      min-width: 220px;
      padding: 11px 14px;
      border-radius: 10px;
      border: 1px solid var(--border);
      background: #090e1a;
      color: var(--text);
      font-size: 1rem;
      font-weight: 600;
    }
    .stat-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    @media (max-width: 640px) {
      .stat-grid { grid-template-columns: 1fr; }
    }
    .stat-box {
      background: #090e1a;
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px;
      text-align: center;
    }
    .stat-label {
      color: var(--muted);
      font-size: 0.8rem;
      margin-bottom: 6px;
    }
    .stat-value {
      font-size: 1.55rem;
      font-weight: 800;
    }
    .student-list {
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .student-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 10px 14px;
      border-radius: 10px;
      border: 1px solid rgba(34, 197, 94, 0.45);
      background: rgba(34, 197, 94, 0.10);
      font-size: 0.95rem;
    }
  </style>
</head>
<body>
  <div class="container teacher-wrap">
    <header>
      <div>
        <h1>Teacher Attendance Dashboard</h1>
        <div class="subtitle">Select your classroom and click Start Attendance (auto-scans for 5 minutes)</div>
      </div>
      <div class="pills">
        <span class="pill" id="enrolledPill">Enrolled Students: 0</span>
      </div>
    </header>

    <section class="card" style="margin-bottom: 16px;">
      <h2>Select Classroom</h2>
      <div class="room-row">
        <select id="roomSelect"></select>
        <button class="btn-green" id="btnStartClass" type="button" style="padding: 11px 20px; font-size: 0.95rem;">Start Attendance (5 Min)</button>
        <button class="btn-danger" id="btnStopClass" type="button" style="padding: 11px 20px; font-size: 0.95rem; display: none;">Stop Attendance</button>
      </div>
      <div id="teacherStatus" class="empty-note">Ready — select a classroom and press Start Attendance.</div>
    </section>

    <div class="stat-grid">
      <div class="stat-box">
        <div class="stat-label">Classroom Status</div>
        <div class="stat-value" id="statusVal" style="color: var(--muted);">Idle</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Time Remaining</div>
        <div class="stat-value" id="timerVal">05:00</div>
      </div>
      <div class="stat-box">
        <div class="stat-label">Students Marked</div>
        <div class="stat-value" id="markedVal" style="color: var(--green);">0</div>
      </div>
    </div>

    <section class="card">
      <h2>
        <span>Present Students in This Class</span>
        <span class="empty-note" id="classLabelNote">—</span>
      </h2>
      <div class="student-list" id="studentList">
        <span class="empty-note">No students marked yet. Click Start Attendance to begin scanning.</span>
      </div>
    </section>
  </div>

  <script>
    const roomSelect = document.getElementById("roomSelect");
    const btnStartClass = document.getElementById("btnStartClass");
    const btnStopClass = document.getElementById("btnStopClass");
    const teacherStatus = document.getElementById("teacherStatus");
    const statusVal = document.getElementById("statusVal");
    const timerVal = document.getElementById("timerVal");
    const markedVal = document.getElementById("markedVal");
    const studentList = document.getElementById("studentList");
    const classLabelNote = document.getElementById("classLabelNote");
    let classrooms = [];

    function fmtTime(sec) {
      const s = Math.max(0, Math.floor(sec || 0));
      const mm = String(Math.floor(s / 60)).padStart(2, "0");
      const ss = String(s % 60).padStart(2, "0");
      return `${mm}:${ss}`;
    }

    function renderTeacherState(data) {
      document.getElementById("enrolledPill").textContent = `Enrolled Students: ${data.enrolled_count || 0}`;
      classrooms = data.classrooms || [];

      const prevSelected = roomSelect.value;
      roomSelect.innerHTML = "";
      if (classrooms.length === 0) {
        const opt = document.createElement("option");
        opt.value = "";
        opt.textContent = "No classrooms configured yet";
        roomSelect.appendChild(opt);
      } else {
        classrooms.forEach((c) => {
          const opt = document.createElement("option");
          opt.value = c.id;
          opt.textContent = c.active ? `${c.classroom} (Scanning...)` : c.classroom;
          roomSelect.appendChild(opt);
        });
        if (prevSelected && classrooms.some((c) => c.id === prevSelected)) {
          roomSelect.value = prevSelected;
        }
      }

      const current = classrooms.find((c) => c.id === roomSelect.value) || classrooms[0];
      if (!current) {
        btnStartClass.disabled = true;
        return;
      }
      btnStartClass.disabled = false;
      classLabelNote.textContent = current.classroom;

      if (current.active) {
        btnStartClass.style.display = "none";
        btnStopClass.style.display = "inline-block";
        statusVal.textContent = "Scanning";
        statusVal.style.color = "var(--green)";
        timerVal.textContent = fmtTime(current.remaining_seconds);
        teacherStatus.textContent = `${current.classroom} attendance is scanning in the background (auto-stops after 5 minutes).`;
      } else {
        btnStartClass.style.display = "inline-block";
        btnStopClass.style.display = "none";
        statusVal.textContent = current.error ? "Offline" : "Idle";
        statusVal.style.color = current.error ? "var(--red)" : "var(--muted)";
        timerVal.textContent = "05:00";
        teacherStatus.textContent = current.error
          ? `Camera error: ${current.error}`
          : `Ready — click Start Attendance to scan ${current.classroom} for 5 minutes.`;
      }

      const students = current.marked_students || [];
      markedVal.textContent = String(students.length);
      studentList.innerHTML = "";
      if (students.length === 0) {
        studentList.innerHTML = '<span class="empty-note">No students marked yet in this session.</span>';
      } else {
        students.forEach((st, i) => {
          const row = document.createElement("div");
          row.className = "student-item";
          const left = document.createElement("strong");
          left.style.color = "var(--green)";
          left.textContent = `${i + 1}. ${st.name} ✓`;
          const right = document.createElement("span");
          right.className = "empty-note";
          right.textContent = st.time || "";
          row.appendChild(left);
          row.appendChild(right);
          studentList.appendChild(row);
        });
      }
    }

    async function refreshTeacher() {
      const res = await fetch("/api/teacher/state");
      if (res.ok) renderTeacherState(await res.json());
    }

    btnStartClass.onclick = async () => {
      const cam_id = roomSelect.value;
      if (!cam_id) return;
      const res = await fetch("/api/teacher/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cam_id, duration_seconds: 300 }),
      });
      if (res.ok) renderTeacherState(await res.json());
      btnStartClass.disabled = true;
      try {
        const res = await fetch("/api/teacher/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ cam_id, duration_seconds: 300 }),
        });
        if (res.ok) renderTeacherState(await res.json());
      } finally {
        btnStartClass.disabled = false;
      }
    };

    btnStopClass.onclick = async () => {
      const cam_id = roomSelect.value;
      if (!cam_id) return;
      const res = await fetch("/api/teacher/stop", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cam_id }),
      });
      if (res.ok) renderTeacherState(await res.json());
    };

    roomSelect.onchange = refreshTeacher;
    refreshTeacher();
    setInterval(refreshTeacher, 1000);
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


STUDENTS_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Students Directory - Face Recognition Attendance</title>
  <style>
__BASE_CSS__
    .dir-stats {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 12px;
      margin-bottom: 16px;
    }
    @media (max-width: 780px) {
      .dir-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    .dir-stat {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 12px 14px;
    }
    .dir-stat-label { color: var(--muted); font-size: 0.78rem; }
    .dir-stat-val { font-size: 1.4rem; font-weight: 800; margin-top: 4px; }
    .filter-bar {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
    }
    .filter-bar input, .filter-bar select {
      padding: 9px 12px;
      border-radius: 8px;
      border: 1px solid var(--border);
      background: #090e1a;
      color: var(--text);
      font-size: 0.9rem;
    }
    .students-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
      gap: 14px;
      margin-top: 16px;
    }
    .student-card {
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px;
      display: flex;
      gap: 14px;
      align-items: flex-start;
    }
    .student-avatar {
      width: 78px;
      height: 78px;
      border-radius: 12px;
      object-fit: cover;
      border: 1px solid var(--border);
      background: #090e1a;
      flex-shrink: 0;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 800;
      font-size: 1.3rem;
      color: #93c5fd;
    }
    .student-info {
      flex: 1;
      min-width: 0;
    }
    .student-name {
      font-size: 1.02rem;
      font-weight: 700;
      margin-bottom: 2px;
    }
    .student-roll {
      color: #93c5fd;
      font-size: 0.82rem;
      font-weight: 600;
      margin-bottom: 6px;
    }
    .student-meta {
      font-size: 0.8rem;
      color: var(--muted);
      line-height: 1.5;
    }
    .student-tags {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
    }
    .tag {
      font-size: 0.74rem;
      padding: 3px 8px;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: #090e1a;
      color: var(--text);
    }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div>
        <h1>Students Directory</h1>
        <div class="subtitle">All registered students, face portraits, roll numbers, branches, courses, and hostel details</div>
      </div>
      <div class="pills">
        <a class="btn-link btn-primary" href="/register">+ Register New Student</a>
        <a class="btn-link" href="/api/students/export">Export CSV</a>
      </div>
    </header>

    <nav class="nav-tabs">
      <a class="nav-tab" href="/">Live Attendance</a>
      <a class="nav-tab" href="/multi">Multi-Camera Grid</a>
      <a class="nav-tab" href="/teacher-dashboard">Teacher Dashboard</a>
      <a class="nav-tab active" href="/students">Students Directory</a>
      <a class="nav-tab" href="/register">+ Register Face</a>
    </nav>

    <div class="dir-stats">
      <div class="dir-stat">
        <div class="dir-stat-label">Total Registered Students</div>
        <div class="dir-stat-val" id="statTotal" style="color: var(--green);">0</div>
      </div>
      <div class="dir-stat">
        <div class="dir-stat-label">Branches</div>
        <div class="dir-stat-val" id="statBranches">0</div>
      </div>
      <div class="dir-stat">
        <div class="dir-stat-label">Courses</div>
        <div class="dir-stat-val" id="statCourses">0</div>
      </div>
      <div class="dir-stat">
        <div class="dir-stat-label">Hostels</div>
        <div class="dir-stat-val" id="statHostels">0</div>
      </div>
    </div>

    <section class="card" style="margin-bottom:14px;">
      <div class="filter-bar">
        <input type="text" id="gsUrlInput" placeholder="Google Sheets Web App URL (https://script.google.com/macros/s/.../exec)" style="flex:1; min-width:260px;" />
        <button type="button" class="btn-green" id="btnSyncSheets">Save &amp; Sync to Google Sheets</button>
        <span class="empty-note" id="gsSyncStatus"></span>
      </div>
    </section>

    <section class="card">
      <div class="filter-bar">
        <input type="text" id="searchInput" placeholder="Search by Name or Roll Number..." style="flex:1; min-width:220px;" />
        <select id="branchFilter"><option value="">All Branches</option></select>
        <select id="courseFilter"><option value="">All Courses</option></select>
        <select id="hostelFilter"><option value="">All Hostels</option></select>
      </div>
    </section>

    <div class="students-grid" id="studentsGrid"></div>
  </div>

  <script>
    const searchInput = document.getElementById("searchInput");
    const branchFilter = document.getElementById("branchFilter");
    const courseFilter = document.getElementById("courseFilter");
    const hostelFilter = document.getElementById("hostelFilter");
    const studentsGrid = document.getElementById("studentsGrid");
    let allStudents = [];

    function populateSelect(sel, label, items) {
      const prev = sel.value;
      sel.innerHTML = `<option value="">${label}</option>`;
      (items || []).forEach((v) => {
        const opt = document.createElement("option");
        opt.value = v;
        opt.textContent = v;
        sel.appendChild(opt);
      });
      if (prev && items.includes(prev)) sel.value = prev;
    }

    function renderStudents() {
      const q = searchInput.value.trim().toLowerCase();
      const bf = branchFilter.value;
      const cf = courseFilter.value;
      const hf = hostelFilter.value;

      const filtered = allStudents.filter((s) => {
        if (bf && s.branch !== bf) return false;
        if (cf && s.course !== cf) return false;
        if (hf && s.hostel_name !== hf) return false;
        if (q) {
          const hay = `${s.name} ${s.roll_number} ${s.branch} ${s.course} ${s.hostel_name}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      });

      studentsGrid.innerHTML = "";
      if (filtered.length === 0) {
        studentsGrid.innerHTML = '<section class="card" style="grid-column:1/-1; text-align:center; padding:28px; color:var(--muted);">No matching students found. Click <b>+ Register New Student</b> to enroll a student.</section>';
        return;
      }

      filtered.forEach((s) => {
        const card = document.createElement("div");
        card.className = "student-card";

        if (s.has_photo) {
          const img = document.createElement("img");
          img.className = "student-avatar";
          img.loading = "lazy";
          img.src = `/api/students/${encodeURIComponent(s.id)}/photo?t=${encodeURIComponent(s.registered_at)}`;
          img.alt = s.name;
          card.appendChild(img);
        } else {
          const fallback = document.createElement("div");
          fallback.className = "student-avatar";
          fallback.textContent = (s.name || "?").slice(0, 2).toUpperCase();
          card.appendChild(fallback);
        }

        const info = document.createElement("div");
        info.className = "student-info";

        const headRow = document.createElement("div");
        headRow.style.cssText = "display:flex; justify-content:space-between; align-items:flex-start; gap:8px;";
        const nameEl = document.createElement("div");
        nameEl.className = "student-name";
        nameEl.textContent = s.name;

        const delBtn = document.createElement("button");
        delBtn.className = "btn-danger";
        delBtn.style.cssText = "padding:3px 8px; font-size:0.75rem;";
        delBtn.textContent = "Delete";
        delBtn.onclick = async () => {
          if (!confirm(`Delete student '${s.name}' and their face data?`)) return;
          const res = await fetch(`/api/enrolled/${encodeURIComponent(s.id)}`, { method: "DELETE" });
          if (res.ok) await loadDirectory();
        };
        headRow.appendChild(nameEl);
        headRow.appendChild(delBtn);

        const rollEl = document.createElement("div");
        rollEl.className = "student-roll";
        rollEl.textContent = `Roll No: ${s.roll_number}`;

        const metaEl = document.createElement("div");
        metaEl.className = "student-meta";
        metaEl.innerHTML =
          `DOB: <b>${s.dob}</b><br>` +
          `Hostel: <b>${s.hostel_name}</b><br>` +
          `Registered: ${s.registered_at}`;

        const tags = document.createElement("div");
        tags.className = "student-tags";
        [s.branch, s.course, s.angles_captured].forEach((val) => {
          if (val && val !== "—") {
            const t = document.createElement("span");
            t.className = "tag";
            t.textContent = val;
            tags.appendChild(t);
          }
        });

        info.appendChild(headRow);
        info.appendChild(rollEl);
        info.appendChild(metaEl);
        info.appendChild(tags);
        card.appendChild(info);
        studentsGrid.appendChild(card);
      });
    }

    async function loadDirectory() {
      const res = await fetch("/api/students");
      if (!res.ok) return;
      const data = await res.json();
      allStudents = data.students || [];
      const sum = data.summary || {};
      document.getElementById("statTotal").textContent = String(sum.total || 0);
      document.getElementById("statBranches").textContent = String((sum.branches || []).length);
      document.getElementById("statCourses").textContent = String((sum.courses || []).length);
      document.getElementById("statHostels").textContent = String((sum.hostels || []).length);
      populateSelect(branchFilter, "All Branches", sum.branches || []);
      populateSelect(courseFilter, "All Courses", sum.courses || []);
      populateSelect(hostelFilter, "All Hostels", sum.hostels || []);
      renderStudents();
    }

    searchInput.oninput = renderStudents;
    branchFilter.onchange = renderStudents;
    courseFilter.onchange = renderStudents;
    hostelFilter.onchange = renderStudents;

    const gsUrlInput = document.getElementById("gsUrlInput");
    const gsSyncStatus = document.getElementById("gsSyncStatus");
    const btnSyncSheets = document.getElementById("btnSyncSheets");

    async function loadSheetsUrl() {
      const res = await fetch("/api/state");
      if (res.ok) {
        const d = await res.json();
        if (d.google_sheets_url && gsUrlInput) {
          gsUrlInput.value = d.google_sheets_url;
        }
      }
    }

    if (btnSyncSheets) {
      btnSyncSheets.onclick = async () => {
        const url = gsUrlInput.value.trim();
        gsSyncStatus.textContent = "Syncing...";
        const res = await fetch("/api/google_sheets/sync_all", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ google_sheets_url: url }),
        });
        const data = await res.json();
        if (res.ok) {
          gsSyncStatus.style.color = "var(--green)";
          gsSyncStatus.textContent = data.message || "Synced to Google Sheets!";
        } else {
          gsSyncStatus.style.color = "var(--red)";
          gsSyncStatus.textContent = data.detail || "Sync failed.";
        }
      };
    }

    loadDirectory();
    loadSheetsUrl();
  </script>
</body>
</html>
""".replace("__BASE_CSS__", BASE_CSS)


STUDENT_REGISTER_UI_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Student Face Registration Form</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 16px;
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: #f5f5f5;
      color: #111111;
    }
    .form-container {
      max-width: 520px;
      margin: 0 auto;
      background: #ffffff;
      border: 1px solid #d4d4d4;
      border-radius: 6px;
      overflow: hidden;
    }
    .gov-header {
      background: #111111;
      color: #ffffff;
      padding: 16px 20px;
      border-bottom: 3px solid #444444;
    }
    .gov-header h1 {
      margin: 0;
      font-size: 1.15rem;
      font-weight: 700;
    }
    .gov-header p {
      margin: 4px 0 0;
      font-size: 0.82rem;
      color: #d4d4d4;
    }
    .form-body {
      padding: 18px 20px 22px;
    }
    .field {
      margin-bottom: 14px;
    }
    .field label {
      display: block;
      font-size: 0.88rem;
      font-weight: 600;
      margin-bottom: 5px;
      color: #111111;
    }
    .field input, .field select {
      width: 100%;
      padding: 10px 12px;
      font-size: 0.95rem;
      border: 1px solid #888888;
      border-radius: 4px;
      background: #ffffff;
      color: #111111;
    }
    .field input:focus, .field select:focus {
      outline: 2px solid #111111;
      border-color: #111111;
    }
    .btn-row {
      display: flex;
      gap: 10px;
      margin-top: 10px;
    }
    .btn-black {
      flex: 1;
      padding: 12px 16px;
      font-size: 0.96rem;
      font-weight: 700;
      background: #111111;
      color: #ffffff;
      border: 1px solid #111111;
      border-radius: 4px;
      cursor: pointer;
    }
    .btn-black:disabled {
      opacity: 0.5;
      cursor: not-allowed;
    }
    .btn-outline {
      padding: 12px 16px;
      font-size: 0.95rem;
      font-weight: 600;
      background: #ffffff;
      color: #111111;
      border: 1px solid #111111;
      border-radius: 4px;
      cursor: pointer;
    }
    .btn-outline:disabled {
      opacity: 0.4;
      cursor: not-allowed;
    }
    .step-banner {
      display: none;
      margin-top: 14px;
      padding: 10px 12px;
      background: #f0f0f0;
      border-left: 4px solid #111111;
      font-size: 0.92rem;
      font-weight: 700;
    }
    .cam-box {
      display: none;
      position: relative;
      margin-top: 12px;
      width: 100%;
      aspect-ratio: 4 / 3;
      background: #000000;
      border: 1px solid #111111;
      border-radius: 4px;
      overflow: hidden;
    }
    .cam-box video {
      width: 100%;
      height: 100%;
      object-fit: cover;
    }
    .cam-box canvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    .prog-wrap {
      display: none;
      margin-top: 10px;
      width: 100%;
      height: 10px;
      background: #e5e5e5;
      border: 1px solid #888888;
      border-radius: 2px;
      overflow: hidden;
    }
    .prog-fill {
      width: 0%;
      height: 100%;
      background: #111111;
      transition: width 0.15s ease;
    }
    .status-msg {
      margin-top: 10px;
      font-size: 0.88rem;
      color: #222222;
      min-height: 20px;
    }
    .success-box {
      display: none;
      margin-top: 14px;
      padding: 14px;
      border: 2px solid #111111;
      background: #fafafa;
      border-radius: 4px;
      font-size: 0.92rem;
      line-height: 1.5;
    }
  </style>
</head>
<body>
  <div class="form-container">
    <div class="gov-header">
      <h1>Student Face Registration Form</h1>
      <p id="headerSub">Step 1 of 2: Fill your student details</p>
    </div>

    <div class="form-body">
      <div id="step1Form">
        <div class="field">
          <label for="sName">Full Name *</label>
          <input type="text" id="sName" placeholder="Enter your full name" required />
        </div>
        <div class="field">
          <label for="sRoll">Roll Number *</label>
          <input type="text" id="sRoll" placeholder="Enter your roll number" required />
        </div>
        <div class="field">
          <label for="sDob">Date of Birth *</label>
          <input type="date" id="sDob" required min="1950-01-01" style="cursor:pointer;" onkeydown="if(event.key!=='Tab')event.preventDefault();" onpaste="return false;" onclick="if(this.showPicker)this.showPicker();" />
        </div>
        <div class="field">
          <label for="sHostel">Hostel Name</label>
          <input type="text" id="sHostel" placeholder="Hostel name or Day Scholar" />
        </div>
        <div class="field">
          <label for="sBranch">Branch *</label>
          <select id="sBranch">
            <option value="">-- Select Branch --</option>
            <option value="Aeronautical Engineering">Aeronautical Engineering</option>
            <option value="Aircraft Maintenance Engineering">Aircraft Maintenance Engineering</option>
            <option value="Agriculture Engineering">Agriculture Engineering</option>
            <option value="Food Engineering">Food Engineering</option>
            <option value="Civil Engineering">Civil Engineering</option>
            <option value="Civil and Environmental Engineering">Civil and Environmental Engineering</option>
            <option value="Computer Science Engineering">Computer Science Engineering</option>
            <option value="CSE (Data Science)">CSE (Data Science)</option>
            <option value="Electrical Engineering">Electrical Engineering</option>
            <option value="Electrical and Computer Engineering">Electrical and Computer Engineering</option>
            <option value="Mechanical Engineering">Mechanical Engineering</option>
            <option value="Mechanical Mechatronics Engineering">Mechanical Mechatronics Engineering</option>
            <option value="Other">Other</option>
          </select>
        </div>
        <div class="field">
          <label for="sCourse">Course *</label>
          <select id="sCourse">
            <option value="">-- Select Course --</option>
            <option value="B.Tech">B.Tech</option>
            <option value="MBA">MBA</option>
            <option value="Diploma">Diploma</option>
          </select>
        </div>

        <div class="status-msg" id="sFormError" style="color:#dc2626; font-weight:600;"></div>

        <div class="btn-row">
          <button type="button" class="btn-black" id="btnNextStep">Next &rarr;</button>
        </div>
      </div>

      <div id="step2Camera" style="display:none;">
        <div style="margin-bottom:12px; padding:12px 14px; border:1px solid #888888; background:#fafafa; border-radius:4px; font-size:0.84rem; line-height:1.55;">
          <strong>Instructions for Best Face Registration:</strong>
          <ul style="margin:6px 0 0 18px; padding:0;">
            <li><strong>Clean Background &amp; Single Person:</strong> Plain wall/background, <b>only 1 face</b> in camera.</li>
            <li><strong>Good Lighting:</strong> Face towards light. Remove mask, cap, or sunglasses.</li>
            <li><strong>4 Quick Angles:</strong> Hold steady at eye level (40–60 cm): Straight → Left → Right → Down.</li>
          </ul>
        </div>

        <div class="step-banner" id="stepBanner" style="display:block;">Step 1/4: Look Straight at Camera</div>

        <div class="cam-box" id="camBox" style="display:block;">
          <video id="sVideo" autoplay playsinline muted></video>
          <canvas id="sCanvas"></canvas>
        </div>

        <div class="prog-wrap" id="progWrap" style="display:block;">
          <div class="prog-fill" id="progFill"></div>
        </div>

        <div class="status-msg" id="sStatus">Starting camera...</div>

        <div class="btn-row">
          <button type="button" class="btn-outline" id="btnBackStep">&larr; Back</button>
          <button type="button" class="btn-black" id="btnRetryScan" style="display:none;">Retry Face Scan</button>
        </div>
      </div>

      <div id="step3Thanks" style="display:none; text-align:center; padding:18px 8px;">
        <div style="font-size:2.2rem; margin-bottom:8px;">&#10004;</div>
        <h2 style="margin:0 0 8px; font-size:1.3rem;">Thank You!</h2>
        <p style="margin:0 0 14px; color:#333333;">Your student profile and 4-angle face scan have been registered successfully.</p>
        <div class="success-box" id="successBox" style="display:block; text-align:left;"></div>
        <p class="status-msg" id="redirectMsg" style="margin-top:12px;">Returning to home page in 4 seconds...</p>
        <div class="btn-row" style="margin-top:12px;">
          <button type="button" class="btn-black" id="btnDoneHome">Back to Home</button>
        </div>
      </div>
    </div>
  </div>

  <script>
    const headerSub = document.getElementById("headerSub");
    const step1Form = document.getElementById("step1Form");
    const step2Camera = document.getElementById("step2Camera");
    const step3Thanks = document.getElementById("step3Thanks");

    const sName = document.getElementById("sName");
    const sRoll = document.getElementById("sRoll");
    const sDob = document.getElementById("sDob");
    if (sDob) sDob.max = new Date().toISOString().split("T")[0];
    const sHostel = document.getElementById("sHostel");
    const sBranch = document.getElementById("sBranch");
    const sCourse = document.getElementById("sCourse");
    const sFormError = document.getElementById("sFormError");

    const btnNextStep = document.getElementById("btnNextStep");
    const btnBackStep = document.getElementById("btnBackStep");
    const btnRetryScan = document.getElementById("btnRetryScan");
    const btnDoneHome = document.getElementById("btnDoneHome");
    const stepBanner = document.getElementById("stepBanner");
    const sVideo = document.getElementById("sVideo");
    const sCanvas = document.getElementById("sCanvas");
    const sCtx = sCanvas.getContext("2d");
    const progFill = document.getElementById("progFill");
    const sStatus = document.getElementById("sStatus");
    const successBox = document.getElementById("successBox");
    const redirectMsg = document.getElementById("redirectMsg");
    const offCanvas = document.createElement("canvas");
    const offCtx = offCanvas.getContext("2d");

    let stream = null;
    let running = false;
    let redirectTimer = null;

    function angleText(n) {
      if (n < 2) return "Step 1/4: Look Straight at Camera";
      if (n < 4) return "Step 2/4: Turn Slightly Left";
      if (n < 6) return "Step 3/4: Turn Slightly Right";
      return "Step 4/4: Tilt Slightly Down";
    }

    function drawFaceBox(bbox, srcW, srcH, color) {
      const rect = sCanvas.getBoundingClientRect();
      if (!rect.width || !rect.height || !bbox) return;
      sCanvas.width = rect.width;
      sCanvas.height = rect.height;
      sCtx.clearRect(0, 0, sCanvas.width, sCanvas.height);
      const scale = Math.max(rect.width / srcW, rect.height / srcH);
      const ox = (rect.width - srcW * scale) / 2;
      const oy = (rect.height - srcH * scale) / 2;
      const [x1, y1, x2, y2] = bbox;
      sCtx.strokeStyle = color;
      sCtx.lineWidth = 3;
      sCtx.strokeRect(ox + x1 * scale, oy + y1 * scale, (x2 - x1) * scale, (y2 - y1) * scale);
    }

    async function stopScan(cancelled = false) {
      running = false;
      if (stream) {
        stream.getTracks().forEach((t) => t.stop());
        stream = null;
      }
      sVideo.srcObject = null;
      if (cancelled) {
        await fetch("/api/enroll/cancel", { method: "POST" }).catch(() => {});
      }
    }

    function goHomeForm() {
      if (redirectTimer) {
        clearInterval(redirectTimer);
        redirectTimer = null;
      }
      window.location.href = "/student-register";
    }

    async function startCameraScan() {
      const name = sName.value.trim();
      const roll = sRoll.value.trim();
      const dob = sDob.value.trim();
      const branch = sBranch.value.trim();
      const course = sCourse.value.trim();

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        sStatus.style.color = "#dc2626";
        sStatus.textContent = "Camera is not supported in this browser or requires HTTPS.";
        btnRetryScan.style.display = "inline-block";
        return;
      }

      await stopScan(true);
      btnRetryScan.style.display = "none";
      progFill.style.width = "0%";
      stepBanner.textContent = angleText(0);
      sStatus.style.color = "#222222";
      sStatus.style.fontWeight = "400";
      sStatus.textContent = "Starting front camera...";

      try {
        stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
          audio: false,
        });
        sVideo.srcObject = stream;
        await sVideo.play();
        running = true;
        sStatus.textContent = "Hold steady and follow the 4 angle steps...";

        let isFirst = true;
        const target = 8;
        while (running) {
          if (!sVideo.videoWidth || !sVideo.videoHeight) {
            await new Promise((r) => setTimeout(r, 50));
            continue;
          }
          offCanvas.width = sVideo.videoWidth;
          offCanvas.height = sVideo.videoHeight;
          offCtx.drawImage(sVideo, 0, 0);
          const blob = await new Promise((r) => offCanvas.toBlob(r, "image/jpeg", 0.85));
          if (!blob || !running) break;

          const fd = new FormData();
          fd.append("name", name);
          fd.append("target_frames", String(target));
          fd.append("reset", isFirst ? "true" : "false");
          fd.append("check_liveness", "true");
          fd.append("roll_number", roll);
          fd.append("dob", dob);
          fd.append("hostel_name", sHostel.value.trim());
          fd.append("branch", branch);
          fd.append("course", course);
          fd.append("file", blob, "frame.jpg");
          isFirst = false;

          const res = await fetch("/api/enroll/frame", { method: "POST", body: fd });
          const data = await res.json();
          const cap = data.captured || 0;
          progFill.style.width = `${Math.round((cap / target) * 100)}%`;

          if (data.status === "no_face") {
            sCtx.clearRect(0, 0, sCanvas.width, sCanvas.height);
            sStatus.style.color = "#222222";
            sStatus.textContent = `Face not clear (${cap}/${target}) — look at the camera.`;
          } else if (data.status === "multiple_faces") {
            sCtx.clearRect(0, 0, sCanvas.width, sCanvas.height);
            sStatus.style.color = "#dc2626";
            sStatus.textContent = data.detail || "2+ faces detected! Keep background clean with only 1 face.";
          } else if (data.status === "too_far") {
            drawFaceBox(data.bbox, data.frame_width, data.frame_height, "#d97706");
            sStatus.style.color = "#b45309";
            sStatus.textContent = data.detail || "Move closer to the camera.";
          } else if (data.status === "already_registered") {
            drawFaceBox(data.bbox, data.frame_width, data.frame_height, "#dc2626");
            sStatus.style.color = "#dc2626";
            sStatus.style.fontWeight = "700";
            sStatus.textContent = data.detail || "Already registered! Double registration is not allowed.";
            btnRetryScan.style.display = "inline-block";
            await stopScan(true);
            break;
          } else if (data.status === "spoof_detected") {
            drawFaceBox(data.bbox, data.frame_width, data.frame_height, "#dc2626");
            sStatus.style.color = "#dc2626";
            sStatus.textContent = "Photo/screen proxy blocked. Please use your real face.";
          } else if (data.status === "capturing") {
            sStatus.style.color = "#222222";
            drawFaceBox(data.bbox, data.frame_width, data.frame_height, "#16a34a");
            stepBanner.textContent = angleText(cap);
            sStatus.textContent = `${angleText(cap)} (${cap}/${target})`;
          } else if (data.status === "complete") {
            await stopScan(false);
            step2Camera.style.display = "none";
            step3Thanks.style.display = "block";
            headerSub.textContent = "Registration Complete";
            successBox.innerHTML =
              `<strong>Student Details Saved:</strong><br>` +
              `Name: ${name}<br>Roll Number: ${roll}<br>Branch: ${branch}<br>Course: ${course}`;
            let secs = 4;
            redirectMsg.textContent = `Returning to home page in ${secs} seconds...`;
            redirectTimer = setInterval(() => {
              secs -= 1;
              if (secs <= 0) {
                goHomeForm();
              } else {
                redirectMsg.textContent = `Returning to home page in ${secs} seconds...`;
              }
            }, 1000);
            break;
          }
          await new Promise((r) => setTimeout(r, 120));
        }
      } catch (err) {
        sStatus.style.color = "#dc2626";
        sStatus.textContent = `Camera error: ${err.message}`;
        btnRetryScan.style.display = "inline-block";
        await stopScan(true);
      }
    }

    btnNextStep.onclick = () => {
      const name = sName.value.trim();
      const roll = sRoll.value.trim();
      const dob = sDob.value.trim();
      const branch = sBranch.value.trim();
      const course = sCourse.value.trim();
      if (!name || !roll || !dob || !branch || !course) {
        sFormError.textContent = "Please fill Name, Roll Number, Date of Birth, Branch, and Course.";
        return;
      }
      sFormError.textContent = "";
      step1Form.style.display = "none";
      step2Camera.style.display = "block";
      headerSub.textContent = "Step 2 of 2: 4-Angle Face Scan";
      startCameraScan();
    };

    btnBackStep.onclick = async () => {
      await stopScan(true);
      step2Camera.style.display = "none";
      step1Form.style.display = "block";
      headerSub.textContent = "Step 1 of 2: Fill your student details";
    };

    btnRetryScan.onclick = startCameraScan;
    btnDoneHome.onclick = goHomeForm;
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host=host, port=port)
