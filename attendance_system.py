"""Real-time multi-face attendance system using InsightFace (buffalo_sc) and OpenCV.

This self-contained desktop script detects and recognizes multiple faces
simultaneously from a webcam or RTSP CCTV stream on CPU (via ONNX Runtime),
verifies live presence with MiniFASNet passive anti-spoofing (blocking mobile
phone photos and printed-photo proxies), applies consecutive-frame anti-flicker
verification, and logs unique session attendance entries to ``attendance.csv``.

Testing Instructions
--------------------
1. Install dependencies:
       pip install -r requirements.txt
2. Run with default laptop webcam:
       python attendance_system.py
   Or run with an office LAN CCTV RTSP stream:
       python attendance_system.py --source "rtsp://user:pass@192.168.1.50:554/Streaming/Channels/101"
3. First run will prompt you to enroll. Follow the on-screen instructions.
4. Once enrolled, the system will automatically enter attendance mode.

Controls
--------
- Attendance window:
    - Press ``Q`` to quit.
    - Press ``R`` to switch back to Enrollment Mode.
- Enrollment window:
    - Press ``Q`` to cancel the current enrollment capture.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import os
import pickle
import re
import socket
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from datetime import datetime

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
EMBEDDINGS_FILE = "embeddings.pkl"
ATTENDANCE_FILE = "attendance.csv"
SETTINGS_FILE = "settings.json"
STUDENTS_DB_FILE = "students_db.json"
STUDENT_FACES_DIR = "student_faces"
GOOGLE_SHEETS_URL_ENV = os.environ.get("GOOGLE_SHEETS_WEBHOOK_URL", "").strip()

# InsightFace's lightweight model pack (~30 MB): combines SCRFD face detection
# (det_500m) and MobileFaceNet ArcFace 512-D recognition (w600k_mbf) for CPU.
MODEL_PACK = "buffalo_sc"
DETECTION_SIZE = (640, 640)
WEBCAM_INDEX = 0
CAMERA_SOURCE_ENV = os.environ.get("CAMERA_SOURCE", "").strip()

# Number of valid face frames averaged per person during enrollment.
# Averaging 15 frames smooths out minor pose/lighting noise into one template.
ENROLL_FRAME_COUNT = 15

# Cosine similarity threshold in [-1.0, 1.0].
# InsightFace ArcFace/MobileFaceNet embeddings are trained with angular margin
# loss on a unit hypersphere, so cosine similarity is the standard metric.
# For buffalo_sc, ~0.40 balances false accepts vs. false rejects on webcams:
# raise toward 0.50 for stricter matching, or lower toward 0.35 in dim light.
SIMILARITY_THRESHOLD = 0.36

# Anti-flicker guard: a recognized LIVE identity must appear in this many
# consecutive frames before attendance is marked in attendance.csv.
# This filters out single-frame motion blur or brief false-positive spikes.
CONSECUTIVE_FRAMES_REQUIRED = 2

# Anti-spoofing (liveness) settings to block mobile phone / photo proxy attacks.
LIVENESS_ENABLED = True
LIVENESS_THRESHOLD = 0.45
ANTI_SPOOF_MODELS_DIR = os.environ.get(
    "ANTI_SPOOF_MODELS_DIR",
    os.path.join(os.path.expanduser("~"), ".insightface", "models", "anti_spoof"),
)
ANTI_SPOOF_SPECS: tuple[tuple[str, float, str], ...] = (
    (
        "MiniFASNetV2.onnx",
        2.7,
        "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx",
    ),
    (
        "MiniFASNetV1SE.onnx",
        4.0,
        "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV1SE.onnx",
    ),
)

_DEFAULT_LIVENESS_LOCK = threading.Lock()
_DEFAULT_LIVENESS_DETECTOR: FaceLivenessDetector | None = None


def parse_camera_source(source: str | int | None = None) -> int | str:
    """Normalize a camera index or RTSP/file source string."""
    if source is None:
        raw = CAMERA_SOURCE_ENV or str(WEBCAM_INDEX)
    elif isinstance(source, int):
        return source
    else:
        raw = str(source).strip()

    if not raw:
        return WEBCAM_INDEX
    if raw.isdigit():
        return int(raw)

    # Auto-encode raw '@' and '#' inside userinfo (e.g. bec@2020 or Pass#123)
    if "://" in raw:
        scheme, rest = raw.split("://", 1)
        slash_idx = rest.find("/")
        authority = rest if slash_idx == -1 else rest[:slash_idx]
        tail = "" if slash_idx == -1 else rest[slash_idx:]
        if "@" in authority:
            userinfo, hostport = authority.rsplit("@", 1)
            userinfo = userinfo.replace("@", "%40").replace("#", "%23")
            raw = f"{scheme}://{userinfo}@{hostport}{tail}"
    return raw


def is_network_stream(source: int | str) -> bool:
    """Return True if ``source`` is an RTSP/HTTP network CCTV stream URL."""
    if not isinstance(source, str):
        return False
    lowered = source.strip().lower()
    return lowered.startswith(("rtsp://", "rtsps://", "http://", "https://"))


def mask_stream_credentials(source: int | str) -> str:
    """Mask embedded username/password credentials when logging stream URLs."""
    if not is_network_stream(source):
        return str(source)
    parsed = urllib.parse.urlsplit(str(source))
    if parsed.password is None and parsed.username is None:
        return str(source)
    host = parsed.hostname or ""
    if ":" in host:
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    user = parsed.username or ""
    auth = f"{user}:***@" if user else "***@"
    return urllib.parse.urlunsplit(
        (parsed.scheme, f"{auth}{host}{port}", parsed.path, parsed.query, parsed.fragment)
    )


def merge_masked_camera_source(
    new_source: str | int,
    existing_source: str | int,
) -> int | str:
    """Preserve stored credentials if the UI submits a ``***``-masked URL."""
    parsed_new = parse_camera_source(new_source)
    if (
        not isinstance(parsed_new, str)
        or not is_network_stream(parsed_new)
        or not isinstance(existing_source, str)
        or not is_network_stream(existing_source)
    ):
        return parsed_new

    new_parts = urllib.parse.urlsplit(parsed_new)
    if new_parts.password != "***":
        return parsed_new

    old_parts = urllib.parse.urlsplit(existing_source)
    if (
        old_parts.password
        and new_parts.hostname == old_parts.hostname
        and new_parts.username == old_parts.username
    ):
        host = new_parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        port = f":{new_parts.port}" if new_parts.port else ""
        user = new_parts.username or ""
        auth = f"{user}:{old_parts.password}@" if user else f"{old_parts.password}@"
        return urllib.parse.urlunsplit(
            (new_parts.scheme, f"{auth}{host}{port}", new_parts.path, new_parts.query, new_parts.fragment)
        )
    return parsed_new


def _hikvision_snapshot_url(rtsp_url: str) -> str | None:
    """Derive Hikvision ISAPI JPEG snapshot URL from an RTSP channel URL."""
    parts = urllib.parse.urlsplit(rtsp_url)
    match = re.search(r"/Streaming/Channels/(\d+)", parts.path, re.IGNORECASE)
    if not match:
        return None
    channel_id = match.group(1)
    host = parts.hostname or ""
    if not host:
        return None
    if ":" in host:
        host = f"[{host}]"
    auth = ""
    if parts.username is not None:
        pwd = f":{parts.password}" if parts.password is not None else ""
        auth = f"{parts.username}{pwd}@"
    return urllib.parse.urlunsplit(
        ("http", f"{auth}{host}", f"/ISAPI/Streaming/channels/{channel_id}/picture", "", "")
    )


def _onvif_snapshot_urls(rtsp_url: str) -> list[str]:
    """Derive ONVIF HTTP JPEG snapshot URLs from a camera RTSP URL."""
    parts = urllib.parse.urlsplit(rtsp_url)
    host = parts.hostname or ""
    if not host:
        return []
    if ":" in host:
        host = f"[{host}]"
    auth = ""
    if parts.username is not None:
        pwd = f":{parts.password}" if parts.password is not None else ""
        auth = f"{parts.username}{pwd}@"
    return [
        urllib.parse.urlunsplit(("http", f"{auth}{host}", "/onvif-http/snapshot", "Profile_2", "")),
        urllib.parse.urlunsplit(("http", f"{auth}{host}", "/onvif-http/snapshot", "Profile_1", "")),
    ]


class HttpSnapshotCapture:
    """OpenCV-compatible capture polling an HTTP/ISAPI/ONVIF JPEG snapshot endpoint."""

    def __init__(self, url: str, timeout: float = 4.0) -> None:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        port = f":{parts.port}" if parts.port else ""
        clean_url = urllib.parse.urlunsplit(
            (parts.scheme, f"{host}{port}", parts.path, parts.query, parts.fragment)
        )
        self._url = clean_url
        self._timeout = timeout
        self._opened = False

        ssl_ctx = ssl.create_default_context()
        ssl_ctx.check_hostname = False
        ssl_ctx.verify_mode = ssl.CERT_NONE

        handlers: list[urllib.request.BaseHandler] = [
            urllib.request.ProxyHandler({}),
            urllib.request.HTTPSHandler(context=ssl_ctx),
        ]
        if parts.username is not None:
            user = urllib.parse.unquote(parts.username)
            pwd = urllib.parse.unquote(parts.password or "")
            mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            mgr.add_password(None, clean_url, user, pwd)
            # Also register HTTPS base in case camera redirects HTTP -> HTTPS.
            https_url = urllib.parse.urlunsplit(
                ("https", f"{host}{port}", parts.path, parts.query, parts.fragment)
            )
            mgr.add_password(None, https_url, user, pwd)
            handlers.append(urllib.request.HTTPDigestAuthHandler(mgr))
            handlers.append(urllib.request.HTTPBasicAuthHandler(mgr))
        self._opener = urllib.request.build_opener(*handlers)

        ok, frame = self.read()
        self._first_frame = frame if ok else None
        self._opened = bool(ok and frame is not None)

    def isOpened(self) -> bool:
        return self._opened

    def set(self, _prop: int, _value: float) -> bool:
        return True

    def grab(self) -> bool:
        return self._opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if getattr(self, "_first_frame", None) is not None:
            frame = self._first_frame
            self._first_frame = None
            return True, frame
        try:
            with self._opener.open(self._url, timeout=self._timeout) as resp:
                raw = resp.read()
            arr = np.frombuffer(raw, dtype=np.uint8)
            frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if frame is None:
                return False, None
            return True, frame
        except (urllib.error.URLError, OSError, TimeoutError, ValueError, cv2.error):
            return False, None

    def release(self) -> None:
        self._opened = False
        self._first_frame = None


def _build_rtsp_digest_header(
    user: str,
    password: str,
    method: str,
    uri: str,
    realm: str,
    nonce: str,
    qop: str = "",
) -> str:
    """Compute an RFC 2617 / 7616 MD5 Digest Authorization header for RTSP."""
    ha1 = hashlib.md5(f"{user}:{realm}:{password}".encode()).hexdigest()
    ha2 = hashlib.md5(f"{method}:{uri}".encode()).hexdigest()
    if qop:
        nc = "00000001"
        cnonce = "12345678"
        resp = hashlib.md5(
            f"{ha1}:{nonce}:{nc}:{cnonce}:{qop}:{ha2}".encode()
        ).hexdigest()
        return (
            f'Digest username="{user}", realm="{realm}", nonce="{nonce}", '
            f'uri="{uri}", response="{resp}", qop={qop}, nc={nc}, cnonce="{cnonce}"'
        )
    resp = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
    return (
        f'Digest username="{user}", realm="{realm}", nonce="{nonce}", '
        f'uri="{uri}", response="{resp}"'
    )


def _recv_rtsp_message(sock: socket.socket) -> tuple[bytes | None, bytes]:
    """Read one complete RTSP header+body message and return ``(msg, extra)``."""
    buf = b""
    while b"\r\n\r\n" not in buf:
        chunk = sock.recv(4096)
        if not chunk:
            return None, b""
        buf += chunk
    head, rest = buf.split(b"\r\n\r\n", 1)
    match = re.search(rb"(?i)Content-Length:\s*(\d+)", head)
    content_len = int(match.group(1)) if match else 0
    while len(rest) < content_len:
        chunk = sock.recv(4096)
        if not chunk:
            break
        rest += chunk
    return head + b"\r\n\r\n" + rest[:content_len], rest[content_len:]


class RtspDigestRelayCapture:
    """Localhost RTSP-over-TCP Digest relay for passwords containing ``#`` or ``%``.

    OpenCV's bundled FFmpeg fails on raw ``#`` in RTSP userinfo and does not
    URL-decode ``%23`` when computing Digest auth. This lightweight relay handles
    RTSP Digest authentication with the decoded password on ``127.0.0.1`` and
    pipes the full-FPS H.264 RTP-over-TCP stream directly to ``cv2.VideoCapture``.
    """

    def __init__(self, rtsp_url: str, timeout: float = 5.0) -> None:
        parts = urllib.parse.urlsplit(rtsp_url)
        self._host = parts.hostname or ""
        self._port = int(parts.port or 554)
        self._user = urllib.parse.unquote(parts.username or "")
        self._password = urllib.parse.unquote(parts.password or "")
        self._timeout = timeout
        self._stop = threading.Event()
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.bind(("127.0.0.1", 0))
        self._srv.listen(1)
        self._srv.settimeout(timeout)
        self._local_port = int(self._srv.getsockname()[1])
        self._thread = threading.Thread(
            target=self._serve_once,
            name="RtspDigestRelay",
            daemon=True,
        )
        self._thread.start()

        path_query = parts.path or "/"
        if parts.query:
            path_query = f"{path_query}?{parts.query}"
        local_url = f"rtsp://127.0.0.1:{self._local_port}{path_query}"
        self._cap = cv2.VideoCapture(local_url, cv2.CAP_FFMPEG)
        with contextlib.suppress(cv2.error, AttributeError):
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _serve_once(self) -> None:
        cli: socket.socket | None = None
        up: socket.socket | None = None
        local_addr = f"127.0.0.1:{self._local_port}".encode("ascii")
        remote_addr = f"{self._host}:{self._port}".encode("ascii")
        realm = ""
        nonce = ""
        qop = ""
        try:
            cli, _ = self._srv.accept()
            cli.settimeout(self._timeout)
            up = socket.create_connection((self._host, self._port), timeout=self._timeout)
            while not self._stop.is_set():
                msg, _ = _recv_rtsp_message(cli)
                if msg is None:
                    break
                text = msg.decode("latin1")
                first, *rest_lines = text.split("\r\n")
                parts = first.split(" ")
                if len(parts) < 2:
                    break
                method = parts[0]
                uri = parts[1].replace(
                    f"127.0.0.1:{self._local_port}", f"{self._host}:{self._port}"
                )
                parts[1] = uri
                headers = [
                    line
                    for line in rest_lines
                    if line != "" and not line.lower().startswith("authorization:")
                ]

                def _send_upstream(
                    req_parts: list[str] = parts,
                    req_headers: list[str] = headers,
                    req_method: str = method,
                    req_uri: str = uri,
                    auth_realm: str = realm,
                    auth_nonce: str = nonce,
                    auth_qop: str = qop,
                ) -> tuple[bytes | None, bytes]:
                    nonlocal up
                    out = [" ".join(req_parts)] + req_headers
                    if auth_realm:
                        out.append(
                            "Authorization: "
                            + _build_rtsp_digest_header(
                                self._user,
                                self._password,
                                req_method,
                                req_uri,
                                auth_realm,
                                auth_nonce,
                                auth_qop,
                            )
                        )
                    payload = ("\r\n".join(out) + "\r\n\r\n").encode("latin1")
                    try:
                        assert up is not None
                        up.sendall(payload)
                        return _recv_rtsp_message(up)
                    except (ConnectionResetError, BrokenPipeError, OSError):
                        if up is not None:
                            with contextlib.suppress(OSError):
                                up.close()
                        up = socket.create_connection(
                            (self._host, self._port), timeout=self._timeout
                        )
                        up.sendall(payload)
                        return _recv_rtsp_message(up)

                resp, up_extra = _send_upstream()
                if resp and resp.startswith(b"RTSP/1.0 401"):
                    rtxt = resp.decode("latin1")
                    rm = re.search(r'realm="([^"]+)"', rtxt)
                    nm = re.search(r'nonce="([^"]+)"', rtxt)
                    qm = re.search(r'qop="([^"]+)"', rtxt)
                    if rm and nm:
                        realm, nonce = rm.group(1), nm.group(1)
                        qop = qm.group(1).split(",")[0].strip() if qm else ""
                        resp, up_extra = _send_upstream(
                            auth_realm=realm, auth_nonce=nonce, auth_qop=qop
                        )
                if resp:
                    head_b, body_b = resp.split(b"\r\n\r\n", 1)
                    head_b = head_b.replace(remote_addr, local_addr)
                    body_b = body_b.replace(remote_addr, local_addr)
                    head_b = re.sub(
                        rb"(?i)Content-Length:\s*\d+",
                        f"Content-Length: {len(body_b)}".encode("ascii"),
                        head_b,
                    )
                    cli.sendall(head_b + b"\r\n\r\n" + body_b + up_extra)
                if method == "PLAY" and resp and b"200 OK" in resp:
                    assert up is not None
                    cli.settimeout(None)
                    up.settimeout(None)

                    def _pipe(src: socket.socket, dst: socket.socket) -> None:
                        try:
                            while not self._stop.is_set():
                                data = src.recv(65536)
                                if not data:
                                    break
                                dst.sendall(data)
                        except OSError:
                            pass

                    t1 = threading.Thread(target=_pipe, args=(cli, up), daemon=True)
                    t2 = threading.Thread(target=_pipe, args=(up, cli), daemon=True)
                    t1.start()
                    t2.start()
                    t1.join()
                    t2.join()
                    break
        except OSError:
            pass
        finally:
            for sock in (cli, up, self._srv):
                if sock is not None:
                    with contextlib.suppress(OSError):
                        sock.close()

    def isOpened(self) -> bool:
        return bool(self._cap.isOpened())

    def read(self) -> tuple[bool, np.ndarray | None]:
        return self._cap.read()

    def set(self, prop_id: int, value: float) -> bool:
        return bool(self._cap.set(prop_id, value))

    def release(self) -> None:
        self._stop.set()
        with contextlib.suppress(OSError):
            self._srv.close()
        with contextlib.suppress(cv2.error, AttributeError):
            self._cap.release()


CAMERA_SOURCE: int | str = parse_camera_source(None)


def load_settings(filepath: str = SETTINGS_FILE) -> dict[str, object]:
    """Load saved camera and threshold settings from ``settings.json``."""
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        return {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_settings(
    settings: dict[str, object],
    filepath: str = SETTINGS_FILE,
) -> None:
    """Persist camera and threshold settings atomically to ``settings.json``."""
    tmp_path = f"{filepath}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    os.replace(tmp_path, filepath)


def safe_student_slug(student_key: str) -> str:
    """Return a filesystem-safe filename stem for a student key."""
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", student_key.strip()).strip("_")
    digest = hashlib.md5(student_key.encode()).hexdigest()[:8]
    return f"{slug or 'student'}_{digest}"


def load_students_db(filepath: str = STUDENTS_DB_FILE) -> dict[str, dict[str, object]]:
    """Load student metadata records keyed by enrolled profile name."""
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        return {}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def save_students_db(
    db: dict[str, dict[str, object]],
    filepath: str = STUDENTS_DB_FILE,
) -> None:
    """Persist student metadata records atomically to ``students_db.json``."""
    parent = os.path.dirname(filepath)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{filepath}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)
    os.replace(tmp_path, filepath)


def save_student_face_image(
    student_key: str,
    frame: np.ndarray,
    bbox: tuple[int, int, int, int] | list[int] | None = None,
    faces_dir: str = STUDENT_FACES_DIR,
) -> str:
    """Crop a portrait around ``bbox`` and save it under ``faces_dir``."""
    os.makedirs(faces_dir, exist_ok=True)
    h, w = frame.shape[:2]
    crop = frame
    if bbox is not None and len(bbox) == 4:
        x1, y1, x2, y2 = (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        pad_x = int(bw * 0.35)
        pad_top = int(bh * 0.45)
        pad_bot = int(bh * 0.35)
        cx1 = max(0, x1 - pad_x)
        cy1 = max(0, y1 - pad_top)
        cx2 = min(w, x2 + pad_x)
        cy2 = min(h, y2 + pad_bot)
        if cx2 > cx1 and cy2 > cy1:
            crop = frame[cy1:cy2, cx1:cx2]
    if crop.shape[1] > 320:
        scale = 320.0 / float(crop.shape[1])
        crop = cv2.resize(crop, (320, max(1, int(crop.shape[0] * scale))))
    filename = f"{safe_student_slug(student_key)}.jpg"
    dest = os.path.join(faces_dir, filename)
    cv2.imwrite(dest, crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return filename


def post_to_google_sheet(
    webhook_url: str,
    payload: dict[str, object],
    timeout: float = 6.0,
) -> tuple[bool, str]:
    """Send a JSON event to a Google Apps Script Web App URL."""
    url = webhook_url.strip()
    if not url or not url.lower().startswith(("http://", "https://")):
        return False, "Google Sheets webhook URL is not configured."
    data = json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return 200 <= resp.status < 400, f"HTTP {resp.status}"
    except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
        return False, str(exc)


def get_execution_providers() -> tuple[list[str], int]:
    """Return ONNX Runtime providers and ctx_id, preferring CUDA GPU if available."""
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"], 0
    return ["CPUExecutionProvider"], -1


def reboot_hikvision_camera(source: int | str, timeout: float = 5.0) -> str:
    """Trigger a Hikvision ISAPI camera reboot to clear wedged RTSP streams."""
    parsed = parse_camera_source(source)
    if not isinstance(parsed, str) or not is_network_stream(parsed):
        raise ValueError("Reboot is only supported for network CCTV camera URLs.")

    parts = urllib.parse.urlsplit(parsed)
    host = parts.hostname or ""
    if not host:
        raise ValueError("Invalid camera URL: missing host.")
    if ":" in host:
        host = f"[{host}]"
    reboot_url = urllib.parse.urlunsplit(("http", host, "/ISAPI/System/reboot", "", ""))

    handlers: list[urllib.request.BaseHandler] = [urllib.request.ProxyHandler({})]
    if parts.username is not None:
        user = urllib.parse.unquote(parts.username)
        pwd = urllib.parse.unquote(parts.password or "")
        mgr = urllib.request.HTTPPasswordMgrWithDefaultRealm()
        mgr.add_password(None, reboot_url, user, pwd)
        handlers.append(urllib.request.HTTPDigestAuthHandler(mgr))
        handlers.append(urllib.request.HTTPBasicAuthHandler(mgr))

    opener = urllib.request.build_opener(*handlers)
    req = urllib.request.Request(reboot_url, data=b"", method="PUT")
    with opener.open(req, timeout=timeout) as resp:
        return f"Reboot triggered on {host} (HTTP {resp.status}). Wait ~30s."


def create_face_app(
    det_size: tuple[int, int] = DETECTION_SIZE,
) -> FaceAnalysis:
    """Initialize and prepare the InsightFace buffalo_sc pipeline (GPU or CPU)."""
    providers, ctx_id = get_execution_providers()
    device_label = "GPU (CUDA)" if ctx_id == 0 else "CPU"
    print(
        f"Loading InsightFace '{MODEL_PACK}' on {device_label} "
        f"(det_size={det_size})..."
    )
    face_app = FaceAnalysis(
        name=MODEL_PACK,
        providers=providers,
    )
    face_app.prepare(ctx_id=ctx_id, det_size=det_size)
    return face_app


def _download_file(url: str, destination: str) -> None:
    """Download ``url`` atomically to ``destination``."""
    os.makedirs(os.path.dirname(destination), exist_ok=True)
    tmp_path = f"{destination}.tmp"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (CCTV-Attendance-System)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp, open(
            tmp_path, "wb"
        ) as out_f:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out_f.write(chunk)
        if os.path.getsize(tmp_path) == 0:
            raise RuntimeError(f"Downloaded empty model file from {url}")
        os.replace(tmp_path, destination)
    except Exception as exc:
        with contextlib.suppress(OSError):
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        raise RuntimeError(
            f"Failed to download anti-spoofing model from {url}: {exc}"
        ) from exc


def ensure_anti_spoof_models(
    models_dir: str = ANTI_SPOOF_MODELS_DIR,
) -> list[tuple[str, float]]:
    """Ensure MiniFASNet ONNX weights exist locally and return ``(path, scale)`` pairs."""
    resolved: list[tuple[str, float]] = []
    for filename, scale, url in ANTI_SPOOF_SPECS:
        model_path = os.path.join(models_dir, filename)
        if not os.path.exists(model_path) or os.path.getsize(model_path) == 0:
            print(f"Downloading anti-spoofing model '{filename}' (~1.7 MB)...")
            _download_file(url, model_path)
        resolved.append((model_path, scale))
    return resolved


class FaceLivenessDetector:
    """Ensemble passive face anti-spoofing detector (MiniFASNetV2 + MiniFASNetV1SE).

    Evaluates each detected face at 2.7x and 4.0x context scales so mobile-phone
    bezels, screen moire/glare, and printed photo edges are detected reliably on CPU.
    """

    def __init__(
        self,
        model_specs: list[tuple[str, float]],
        providers: list[str] | None = None,
    ) -> None:
        if not model_specs:
            raise ValueError("At least one anti-spoofing ONNX model is required.")

        selected_providers = providers or get_execution_providers()[0]
        self._models: list[
            tuple[ort.InferenceSession, str, str, tuple[int, int], float]
        ] = []
        for model_path, scale in model_specs:
            session = ort.InferenceSession(model_path, providers=selected_providers)
            input_cfg = session.get_inputs()[0]
            output_cfg = session.get_outputs()[0]
            in_h = int(input_cfg.shape[2]) if len(input_cfg.shape) >= 4 else 80
            in_w = int(input_cfg.shape[3]) if len(input_cfg.shape) >= 4 else 80
            self._models.append(
                (session, input_cfg.name, output_cfg.name, (in_w, in_h), float(scale))
            )

    @staticmethod
    def _crop_face_with_scale(
        image: np.ndarray,
        bbox_xyxy: np.ndarray | list[float] | tuple[float, ...],
        scale: float,
        out_size: tuple[int, int] = (80, 80),
    ) -> np.ndarray | None:
        """Expand ``bbox_xyxy`` by ``scale`` within bounds and resize to ``out_size``."""
        if image is None or image.size == 0:
            return None
        src_h, src_w = image.shape[:2]
        if src_h < 2 or src_w < 2:
            return None

        x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
        box_w = max(1.0, x2 - x1)
        box_h = max(1.0, y2 - y1)

        eff_scale = min((src_h - 1) / box_h, (src_w - 1) / box_w, scale)
        new_w = box_w * eff_scale
        new_h = box_h * eff_scale

        center_x = x1 + box_w / 2.0
        center_y = y1 + box_h / 2.0

        cx1 = max(0, min(src_w - 1, int(center_x - new_w / 2.0)))
        cy1 = max(0, min(src_h - 1, int(center_y - new_h / 2.0)))
        cx2 = max(cx1, min(src_w - 1, int(center_x + new_w / 2.0)))
        cy2 = max(cy1, min(src_h - 1, int(center_y + new_h / 2.0)))

        cropped = image[cy1 : cy2 + 1, cx1 : cx2 + 1]
        if cropped.size == 0:
            return None
        return cv2.resize(cropped, out_size)

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        """Compute numerically stable softmax across class logits."""
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / np.sum(exps, axis=1, keepdims=True)

    def predict(
        self,
        frame: np.ndarray,
        bbox_xyxy: np.ndarray | list[float] | tuple[float, ...],
        threshold: float = LIVENESS_THRESHOLD,
    ) -> dict[str, object]:
        """Classify a face detection as live ``Real`` or ``Spoof/Proxy``.

        MiniFASNet outputs 3 classes: ``[print_attack, real_live, screen_replay]``.
        """
        probs_sum = np.zeros(3, dtype=np.float64)
        ran_models = 0

        for session, input_name, output_name, out_size, scale in self._models:
            crop = self._crop_face_with_scale(frame, bbox_xyxy, scale, out_size)
            if crop is None:
                continue
            tensor = crop.astype(np.float32).transpose(2, 0, 1)[None, ...]
            logits = session.run([output_name], {input_name: tensor})[0]
            probs_sum += self._softmax(np.asarray(logits, dtype=np.float64))[0]
            ran_models += 1

        if ran_models == 0:
            return {
                "is_real": False,
                "liveness_score": 0.0,
                "spoof_type": "Invalid Crop",
                "print_score": 0.0,
                "replay_score": 0.0,
            }

        avg_probs = probs_sum / float(ran_models)
        print_prob = float(avg_probs[0])
        real_prob = float(avg_probs[1])
        replay_prob = float(avg_probs[2])

        is_real = real_prob >= float(threshold)
        if is_real:
            spoof_type = "Real"
        elif replay_prob >= print_prob:
            spoof_type = "Screen/Replay"
        else:
            spoof_type = "Photo/Print"

        return {
            "is_real": is_real,
            "liveness_score": round(real_prob, 4),
            "spoof_type": spoof_type,
            "print_score": round(print_prob, 4),
            "replay_score": round(replay_prob, 4),
        }


def create_liveness_detector(
    models_dir: str = ANTI_SPOOF_MODELS_DIR,
) -> FaceLivenessDetector:
    """Download (if missing) and load the MiniFASNet anti-spoofing ensemble."""
    model_specs = ensure_anti_spoof_models(models_dir)
    return FaceLivenessDetector(model_specs)


def _get_default_liveness_detector() -> FaceLivenessDetector:
    """Thread-safe lazy singleton so liveness cannot be skipped accidentally."""
    global _DEFAULT_LIVENESS_DETECTOR
    with _DEFAULT_LIVENESS_LOCK:
        if _DEFAULT_LIVENESS_DETECTOR is None:
            _DEFAULT_LIVENESS_DETECTOR = create_liveness_detector()
        return _DEFAULT_LIVENESS_DETECTOR


def _extract_embedding(face: object) -> np.ndarray | None:
    """Return a 1-D float32 512-D embedding from an InsightFace Face object."""
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = getattr(face, "embedding", None)
    if emb is None:
        return None
    return np.asarray(emb, dtype=np.float32).flatten()


def _bbox_area(face: object) -> float:
    """Calculate bounding-box area (used to pick the largest face in frame)."""
    x1, y1, x2, y2 = face.bbox[:4]
    return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))


def _clamp_bbox(
    bbox: np.ndarray,
    frame_shape: tuple[int, int, int],
) -> tuple[int, int, int, int]:
    """Clamp bounding-box coordinates safely inside image boundaries."""
    height, width = frame_shape[:2]
    x1 = max(0, min(width - 1, int(bbox[0])))
    y1 = max(0, min(height - 1, int(bbox[1])))
    x2 = max(0, min(width - 1, int(bbox[2])))
    y2 = max(0, min(height - 1, int(bbox[3])))
    return x1, y1, x2, y2


def _open_webcam(source: int | str = WEBCAM_INDEX) -> cv2.VideoCapture | HttpSnapshotCapture:
    """Open a local webcam index, RTSP CCTV stream, or HTTP snapshot stream."""
    parsed = parse_camera_source(source)
    if isinstance(parsed, str) and parsed.lower().startswith(("http://", "https://")):
        lower_path = urllib.parse.urlsplit(parsed).path.lower()
        if lower_path.endswith(("/picture", "/snapshot", ".jpg", ".jpeg")):
            snap = HttpSnapshotCapture(parsed)
            if snap.isOpened():
                return snap
            snap.release()
            safe_source = mask_stream_credentials(parsed)
            raise RuntimeError(
                f"Unable to open HTTP snapshot stream '{safe_source}'."
            )

    if is_network_stream(parsed):
        # Force TCP + low-delay FFmpeg options to minimize RTSP buffering lag.
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0|stimeout;5000000",
        )
        cap = cv2.VideoCapture(parsed, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(parsed)

    with contextlib.suppress(cv2.error, AttributeError):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    if not cap.isOpened():
        cap.release()
        if isinstance(parsed, str) and parsed.lower().startswith("rtsp://"):
            parts = urllib.parse.urlsplit(parsed)
            if parts.hostname and (parts.username or parts.password):
                relay = RtspDigestRelayCapture(parsed)
                if relay.isOpened():
                    print(
                        "[CAMERA] Connected at full RTSP FPS via local Digest relay "
                        f"'{mask_stream_credentials(parsed)}'"
                    )
                    return relay
                relay.release()
            # Fallback for Hikvision ISAPI or ONVIF HTTP snapshot endpoints.
        if isinstance(parsed, str) and parsed.lower().startswith("rtsp://"):
            fallback_urls: list[str] = []
            hik_url = _hikvision_snapshot_url(parsed)
            if hik_url:
                fallback_urls.append(hik_url)
            fallback_urls.extend(_onvif_snapshot_urls(parsed))
            for snap_url in fallback_urls:
                snap = HttpSnapshotCapture(snap_url)
                if snap.isOpened():
                    print(
                        "[CAMERA] RTSP stream unavailable; using HTTP snapshot "
                        f"stream '{mask_stream_credentials(snap_url)}'"
                    )
                    return snap
                snap.release()
        safe_source = mask_stream_credentials(parsed)
        raise RuntimeError(
            f"Unable to open camera source '{safe_source}'. "
            "Check camera permissions, LAN/RTSP URL, and close other apps using it."
        )
    return cap


class ThreadedVideoStream:
    """Background frame grabber that keeps only the latest frame and auto-reconnects.

    Prevents OpenCV's internal RTSP buffer from building multi-second lag while
    InsightFace and MiniFASNet run inference on CPU.
    """

    def __init__(
        self,
        source: int | str = WEBCAM_INDEX,
        opener: Callable[[int | str], cv2.VideoCapture] | None = None,
    ) -> None:
        self.source = parse_camera_source(source)
        self._opener = opener or _open_webcam
        self._cap = self._opener(self.source)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._latest_frame: np.ndarray | None = None
        self._frame_seq = 0
        self._last_read_seq = 0
        self._last_error: str | None = None
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="ThreadedVideoStreamReader",
            daemon=True,
        )
        self._thread.start()

    def _reconnect(self) -> bool:
        """Close and reopen the capture device for network CCTV recovery."""
        with contextlib.suppress(cv2.error, AttributeError, OSError):
            self._cap.release()
        backoff = 1.0
        while not self._stop_event.is_set():
            try:
                self._cap = self._opener(self.source)
                self._last_error = None
                return True
            except RuntimeError as exc:
                self._last_error = str(exc)
                if self._stop_event.wait(backoff):
                    return False
                backoff = min(5.0, backoff * 1.5)
        return False

    def _reader_loop(self) -> None:
        failures = 0
        network = is_network_stream(self.source)
        while not self._stop_event.is_set():
            ret, frame = self._cap.read()
            if not ret or frame is None:
                failures += 1
                if network and failures >= 15:
                    failures = 0
                    if not self._reconnect():
                        break
                    continue
                time.sleep(0.01)
                continue

            failures = 0
            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1

    def read(self, timeout: float = 2.0) -> tuple[bool, np.ndarray | None]:
        """Return the newest unread frame if available within ``timeout`` seconds."""
        deadline = time.monotonic() + max(0.0, timeout)
        while not self._stop_event.is_set():
            with self._lock:
                if (
                    self._latest_frame is not None
                    and self._frame_seq != self._last_read_seq
                ):
                    self._last_read_seq = self._frame_seq
                    return True, self._latest_frame.copy()
            if time.monotonic() >= deadline:
                with self._lock:
                    if self._latest_frame is not None:
                        return True, self._latest_frame.copy()
                return False, None
            time.sleep(0.005)
        return False, None

    def release(self) -> None:
        """Stop the background reader and release the underlying camera handle."""
        self._stop_event.set()
        if self._thread.is_alive():
            with contextlib.suppress(RuntimeError):
                self._thread.join(timeout=1.5)
        with contextlib.suppress(cv2.error, AttributeError, OSError):
            self._cap.release()


def _draw_label(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float = 0.65,
) -> None:
    """Render readable text with a dark outline over any background."""
    cv2.putText(
        frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4
    )
    cv2.putText(
        frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2
    )


def _window_closed(window_name: str) -> bool:
    """Return True if the user closed the OpenCV window via its title bar."""
    try:
        prop = cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        return True

    # WND_PROP_VISIBLE reliably reports 0.0 after closing on Windows Win32,
    # whereas some macOS/Linux/Wayland backends return 0 or -1 even when open.
    if sys.platform == "win32" and isinstance(prop, (int, float)):
        return prop == 0.0
    return False


def _log_attendance_csv(
    name: str,
    filepath: str = ATTENDANCE_FILE,
) -> tuple[str, str]:
    """Append a single ``Name,Date,Time`` row to ``attendance.csv``."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    file_exists = os.path.exists(filepath)
    is_empty = (not file_exists) or (os.path.getsize(filepath) == 0)

    with open(filepath, mode="a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if is_empty:
            writer.writerow(["Name", "Date", "Time"])
        writer.writerow([name, date_str, time_str])
        csv_file.flush()

    return date_str, time_str


def load_embeddings(filepath: str = EMBEDDINGS_FILE) -> dict[str, np.ndarray]:
    """Load the saved ``{name: 512-D embedding}`` dictionary from pickle.

    Returns an empty dictionary if the file does not exist, is empty, or
    cannot be parsed cleanly.
    """
    if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
        return {}

    try:
        with open(filepath, "rb") as f:
            data = pickle.load(f)
    except (pickle.UnpicklingError, EOFError, OSError) as exc:
        print(f"Warning: Could not load '{filepath}' ({exc}). Starting fresh.")
        return {}

    if not isinstance(data, dict):
        print(
            f"Warning: Unexpected format in '{filepath}'. Returning empty DB."
        )
        return {}

    out: dict[str, np.ndarray] = {}
    for name, emb in data.items():
        arr = np.asarray(emb, dtype=np.float32)
        out[str(name)] = arr if arr.ndim == 2 else arr.flatten()
    return out


def save_embeddings(
    db: dict[str, np.ndarray],
    filepath: str = EMBEDDINGS_FILE,
) -> None:
    """Persist the ``{name: embedding}`` dictionary to a pickle file."""
    with open(filepath, "wb") as f:
        pickle.dump(db, f, protocol=pickle.HIGHEST_PROTOCOL)


def compute_similarity(emb1: np.ndarray, emb2: np.ndarray) -> float:
    """Compute cosine similarity between two 512-D face embeddings.

    InsightFace's ``normed_embedding`` is already L2-normalized, making cosine
    similarity equivalent to a dot product. We still normalize explicitly by
    both vector norms so this helper remains exact for any averaged or raw
    embedding vector, and return ``0.0`` if either vector has zero norm.
    """
    vec1 = np.asarray(emb1, dtype=np.float32).flatten()
    vec2 = np.asarray(emb2, dtype=np.float32).flatten()

    norm1 = float(np.linalg.norm(vec1))
    norm2 = float(np.linalg.norm(vec2))
    if norm1 == 0.0 or norm2 == 0.0:
        return 0.0

    return float(np.dot(vec1, vec2) / (norm1 * norm2))


def _find_best_match(
    embedding: np.ndarray,
    db: dict[str, np.ndarray],
    threshold: float = SIMILARITY_THRESHOLD,
) -> tuple[str, float]:
    """Compare one face embedding against all enrolled templates.

    Returns ``(matched_name, best_score)`` if the highest cosine similarity
    meets or exceeds ``threshold``; otherwise returns ``("Unknown", best_score)``.
    """
    best_name = "Unknown"
    best_score = -1.0

    for enrolled_name, template_emb in db.items():
        if isinstance(template_emb, np.ndarray) and template_emb.ndim == 2:
            score = max(
                (compute_similarity(embedding, row) for row in template_emb),
                default=-1.0,
            )
        else:
            score = compute_similarity(embedding, template_emb)
        if score > best_score:
            best_score = score
            best_name = enrolled_name

    if best_score >= threshold:
        return best_name, best_score
    return "Unknown", max(0.0, best_score)


def average_normalized_embedding(
    embeddings: list[np.ndarray],
) -> np.ndarray | None:
    """Average face embeddings across frames and L2-normalize to unit length."""
    if not embeddings:
        return None
    mean_embedding = np.mean(embeddings, axis=0).astype(np.float32)
    norm = float(np.linalg.norm(mean_embedding))
    if norm == 0.0:
        return None
    return (mean_embedding / norm).astype(np.float32)


def build_multi_angle_templates(
    embeddings: list[np.ndarray],
    group_size: int = 3,
) -> np.ndarray | None:
    """Build per-angle normalized templates ``(K, 512)`` to prevent angle dilution."""
    if not embeddings:
        return None
    if len(embeddings) <= group_size:
        return average_normalized_embedding(embeddings)
    rows: list[np.ndarray] = []
    for idx in range(0, len(embeddings), group_size):
        chunk_tpl = average_normalized_embedding(embeddings[idx : idx + group_size])
        if chunk_tpl is not None:
            rows.append(chunk_tpl)
    if not rows:
        return None
    if len(rows) == 1:
        return rows[0]
    return np.stack(rows, axis=0).astype(np.float32)


def _effective_similarity_threshold(
    bbox_xyxy: tuple[int, int, int, int],
    base_threshold: float,
) -> float:
    """Slightly relax cosine threshold for small/distant CCTV faces."""
    face_dim = max(bbox_xyxy[2] - bbox_xyxy[0], bbox_xyxy[3] - bbox_xyxy[1])
    if face_dim < 55:
        return min(0.34, max(0.28, float(base_threshold) - 0.06))
    if face_dim < 75:
        return min(0.38, max(0.32, float(base_threshold) - 0.03))
    return float(base_threshold)


def _effective_liveness_threshold(
    bbox_xyxy: tuple[int, int, int, int],
    base_threshold: float,
) -> float:
    """Scale liveness threshold for small/distant overhead CCTV faces.

    MiniFASNet loses skin-texture detail on compressed <80px CCTV crops and
    can score real walking faces 0.07-0.21; keep strict ``base_threshold``
    for close faces (>=80px) where phone/photo proxies are held up.
    """
    face_dim = max(bbox_xyxy[2] - bbox_xyxy[0], bbox_xyxy[3] - bbox_xyxy[1])
    if face_dim < 55:
        return min(float(base_threshold), 0.05)
    if face_dim < 80:
        return min(float(base_threshold), 0.20)
    return float(base_threshold)


def process_attendance_frame(
    frame: np.ndarray,
    face_app: FaceAnalysis,
    db: dict[str, np.ndarray],
    consecutive_counts: dict[str, int],
    session_logged: set[str],
    threshold: float = SIMILARITY_THRESHOLD,
    consecutive_required: int = CONSECUTIVE_FRAMES_REQUIRED,
    attendance_path: str = ATTENDANCE_FILE,
    liveness_detector: object | None = None,
    liveness_threshold: float = LIVENESS_THRESHOLD,
    require_liveness: bool = LIVENESS_ENABLED,
    spoof_events: list[dict[str, object]] | None = None,
) -> tuple[list[dict[str, object]], list[str]]:
    """Detect faces, verify anti-spoof liveness, apply anti-flicker, and log attendance.

    Returns ``(detections, newly_marked_entries)`` where each detection dict
    contains ``bbox``, ``name``, ``score``, ``streak``, ``marked``, ``is_real``,
    ``spoof``, ``liveness_score``, and ``spoof_type``.
    Spoof/proxy faces (e.g. photo on a mobile phone) never increment streaks and
    never write attendance rows.
    """
    faces = face_app.get(frame)
    detector = None
    if require_liveness and faces:
        detector = (
            liveness_detector
            if liveness_detector is not None
            else _get_default_liveness_detector()
        )

    frame_recognized_names: set[str] = set()
    raw_detections: list[dict[str, object]] = []

    if faces:
        for face in faces:
            emb = _extract_embedding(face)
            if emb is None:
                continue
            clamped_bbox = _clamp_bbox(face.bbox, frame.shape)
            if (clamped_bbox[2] - clamped_bbox[0]) < 16 or (
                clamped_bbox[3] - clamped_bbox[1]
            ) < 16:
                continue
            effective_sim_thresh = _effective_similarity_threshold(
                clamped_bbox, threshold
            )
            matched_name, best_score = _find_best_match(
                emb, db, effective_sim_thresh
            )

            if require_liveness and detector is not None:
                effective_liv_thresh = _effective_liveness_threshold(
                    clamped_bbox, liveness_threshold
                )
                live_info = detector.predict(  # type: ignore[attr-defined]
                    frame, face.bbox, threshold=effective_liv_thresh
                )
                is_real = bool(live_info["is_real"])
                liveness_score = float(live_info["liveness_score"])
                spoof_type = str(live_info["spoof_type"])
            else:
                is_real = True
                liveness_score = 1.0
                spoof_type = "Disabled"

            is_spoof = not is_real
            if is_real and matched_name != "Unknown":
                frame_recognized_names.add(matched_name)
            elif is_spoof:
                event = {
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "attempted_name": matched_name,
                    "similarity": round(float(best_score), 4),
                    "liveness_score": round(liveness_score, 4),
                    "spoof_type": spoof_type,
                }
                if spoof_events is not None:
                    spoof_events.append(event)
                target_label = (
                    f"for '{matched_name}'"
                    if matched_name != "Unknown"
                    else "(Unknown face)"
                )
                print(
                    f"[SPOOF BLOCKED] {spoof_type} proxy attempt {target_label} "
                    f"(liveness={liveness_score:.2f}, sim={best_score:.2f})"
                )

            raw_detections.append(
                {
                    "bbox": clamped_bbox,
                    "name": matched_name,
                    "score": round(float(best_score), 4),
                    "is_real": is_real,
                    "spoof": is_spoof,
                    "liveness_score": round(liveness_score, 4),
                    "spoof_type": spoof_type,
                }
            )

    # Anti-flicker consecutive-frame logic: increment streaks only for LIVE
    # names seen in this frame, and reset streaks to 0 for absent or spoofed names.
    tracked_names = set(consecutive_counts.keys()) | frame_recognized_names
    for person_name in tracked_names:
        if person_name in frame_recognized_names:
            consecutive_counts[person_name] = (
                consecutive_counts.get(person_name, 0) + 1
            )
        else:
            consecutive_counts[person_name] = 0

    newly_marked: list[str] = []
    for person_name in sorted(frame_recognized_names):
        if (
            consecutive_counts[person_name] >= consecutive_required
            and person_name not in session_logged
        ):
            date_str, time_str = _log_attendance_csv(
                person_name, attendance_path
            )
            session_logged.add(person_name)
            newly_marked.append(person_name)
            print(
                f"[ATTENDANCE] {person_name} marked present at "
                f"{date_str} {time_str}"
            )

    detections: list[dict[str, object]] = []
    for raw_det in raw_detections:
        matched_name = str(raw_det["name"])
        is_spoof = bool(raw_det["spoof"])
        detections.append(
            {
                "bbox": raw_det["bbox"],
                "name": matched_name,
                "score": raw_det["score"],
                "streak": consecutive_counts.get(matched_name, 0)
                if (not is_spoof and matched_name != "Unknown")
                else 0,
                "marked": (not is_spoof) and (matched_name in session_logged),
                "is_real": raw_det["is_real"],
                "spoof": is_spoof,
                "liveness_score": raw_det["liveness_score"],
                "spoof_type": raw_det["spoof_type"],
            }
        )

    return detections, newly_marked


def annotate_attendance_frame(
    frame: np.ndarray,
    detections: list[dict[str, object]],
    enrolled_count: int,
    marked_count: int,
    consecutive_required: int = CONSECUTIVE_FRAMES_REQUIRED,
    hud_hint: str = "Q: Quit | R: Enroll",
) -> None:
    """Draw recognition bounding boxes, anti-spoof warnings, and HUD on ``frame``."""
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]  # type: ignore[misc]
        matched_name = str(det["name"])
        score = float(det["score"])  # type: ignore[arg-type]
        streak = int(det["streak"])  # type: ignore[arg-type]
        marked = bool(det["marked"])
        is_spoof = bool(det.get("spoof", False))
        liveness_score = float(det.get("liveness_score", 1.0))  # type: ignore[arg-type]
        spoof_type = str(det.get("spoof_type", "Spoof"))

        if is_spoof:
            color = (0, 0, 255)
            who = f": {matched_name}" if matched_name != "Unknown" else ""
            label = f"SPOOF ({spoof_type}){who} [L:{liveness_score:.2f}]"
        elif matched_name == "Unknown":
            color = (0, 128, 255)
            label = f"Unknown ({score:.2f}) [Real:{liveness_score:.2f}]"
        elif marked:
            color = (0, 255, 0)
            label = f"{matched_name} ({score:.2f}) [Marked]"
        else:
            color = (0, 200, 255)
            label = (
                f"{matched_name} ({score:.2f}) "
                f"[{streak}/{consecutive_required}]"
            )

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label_y = y1 - 10 if y1 > 28 else y1 + 22
        _draw_label(frame, label, (x1, label_y), color)

    hud_text = (
        f"Enrolled: {enrolled_count} | Marked: {marked_count}"
        + (f" | {hud_hint}" if hud_hint else "")
    )
    _draw_label(
        frame,
        hud_text,
        (15, frame.shape[0] - 15),
        (255, 255, 255),
        scale=0.6,
    )


def enroll_person(
    name: str,
    face_app: FaceAnalysis | None = None,
    embeddings_path: str = EMBEDDINGS_FILE,
    target_frames: int = ENROLL_FRAME_COUNT,
    camera_source: int | str = CAMERA_SOURCE,
    liveness_detector: object | None = None,
    liveness_threshold: float = LIVENESS_THRESHOLD,
    require_liveness: bool = LIVENESS_ENABLED,
) -> bool:
    """Capture 10-15 live frames for ``name`` and save their average template.

    For each captured frame, detects all faces, picks the largest face (assuming
    the person being enrolled is closest to the camera), verifies liveness so
    mobile-phone photos cannot be enrolled as proxies, and collects its 512-D
    embedding. Once ``target_frames`` samples are gathered, the vectors are
    averaged, re-normalized to unit length, and stored in ``embeddings.pkl``.
    """
    clean_name = name.strip()
    if not clean_name:
        print("Name cannot be empty. Enrollment cancelled.")
        return False

    if face_app is None:
        face_app = create_face_app()
    if require_liveness and liveness_detector is None:
        liveness_detector = _get_default_liveness_detector()

    window_name = "Face Enrollment (Press 'Q' to cancel)"
    captured_embeddings: list[np.ndarray] = []
    consecutive_read_failures = 0

    print(
        f"\nStarting enrollment for '{clean_name}'. "
        f"Look at the camera until {target_frames} live frames are captured..."
    )

    cap = _open_webcam(camera_source)
    try:
        while len(captured_embeddings) < target_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_read_failures += 1
                if consecutive_read_failures > 30:
                    print("Error: Camera stopped returning frames.")
                    return False
                cv2.waitKey(10)
                continue
            consecutive_read_failures = 0

            display_frame = frame.copy()
            faces = face_app.get(frame)

            if not faces:
                # Gracefully skip frames with no face while keeping preview live.
                _draw_label(
                    display_frame,
                    "No face detected - please face the camera",
                    (20, 35),
                    (0, 0, 255),
                    scale=0.7,
                )
            else:
                # Select the largest bounding box so background bystanders are ignored.
                largest_face = max(faces, key=_bbox_area)
                x1, y1, x2, y2 = _clamp_bbox(
                    largest_face.bbox, display_frame.shape
                )
                is_real = True
                liveness_score = 1.0
                spoof_type = "Disabled"
                if require_liveness and liveness_detector is not None:
                    live_info = liveness_detector.predict(  # type: ignore[attr-defined]
                        frame, largest_face.bbox, threshold=liveness_threshold
                    )
                    is_real = bool(live_info["is_real"])
                    liveness_score = float(live_info["liveness_score"])
                    spoof_type = str(live_info["spoof_type"])

                if not is_real:
                    cv2.rectangle(
                        display_frame, (x1, y1), (x2, y2), (0, 0, 255), 2
                    )
                    _draw_label(
                        display_frame,
                        f"SPOOF BLOCKED ({spoof_type} {liveness_score:.2f}) - Use live face",
                        (20, 35),
                        (0, 0, 255),
                        scale=0.65,
                    )
                else:
                    emb = _extract_embedding(largest_face)
                    if emb is not None:
                        captured_embeddings.append(emb)
                        cv2.rectangle(
                            display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2
                        )

                    progress_text = (
                        f"Enrolling {clean_name}: "
                        f"{len(captured_embeddings)}/{target_frames}"
                    )
                    _draw_label(
                        display_frame,
                        progress_text,
                        (20, 35),
                        (0, 255, 0),
                        scale=0.8,
                    )

            cv2.imshow(window_name, display_frame)
            key = cv2.waitKey(50) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or _window_closed(window_name):
                print(f"Enrollment cancelled for '{clean_name}'.")
                return False
    finally:
        cap.release()
        cv2.destroyAllWindows()

    # Average all captured embeddings and re-normalize to unit length so the
    # template stays on the L2 unit sphere for accurate cosine similarity.
    template_embedding = average_normalized_embedding(captured_embeddings)
    if template_embedding is None:
        print("Failed to compute a valid embedding template.")
        return False

    db = load_embeddings(embeddings_path)
    db[clean_name] = template_embedding
    save_embeddings(db, embeddings_path)

    print(f"Saved averaged 512-D template for '{clean_name}' ({len(db)} total).")
    print("Enrollment complete. Press 'Q' to quit, or continue adding more people.")
    return True


def run_attendance(
    face_app: FaceAnalysis | None = None,
    logged_names: set[str] | None = None,
    embeddings_path: str = EMBEDDINGS_FILE,
    attendance_path: str = ATTENDANCE_FILE,
    camera_source: int | str = CAMERA_SOURCE,
    threshold: float = SIMILARITY_THRESHOLD,
    consecutive_required: int = CONSECUTIVE_FRAMES_REQUIRED,
    liveness_detector: object | None = None,
    liveness_threshold: float = LIVENESS_THRESHOLD,
    require_liveness: bool = LIVENESS_ENABLED,
) -> str:
    """Run the real-time multi-face webcam or RTSP CCTV attendance loop.

    Returns:
        ``"quit"`` when the user presses ``'Q'`` or closes the window, or
        ``"enroll"`` when the database is empty or the user presses ``'R'``.
    """
    db = load_embeddings(embeddings_path)
    if not db:
        print("No enrolled faces found. Switching to Enrollment Mode...")
        return "enroll"

    if face_app is None:
        face_app = create_face_app()
    if require_liveness and liveness_detector is None:
        liveness_detector = _get_default_liveness_detector()

    # Track names already written to attendance.csv during this session so the
    # same person is never logged twice in one run.
    session_logged = logged_names if logged_names is not None else set()

    # Per-name consecutive-frame counter for anti-flicker verification.
    # Tracking streaks per name (rather than one global variable) ensures
    # multiple simultaneous faces never interfere with each other's counts.
    consecutive_counts: dict[str, int] = {}

    window_name = "Face Recognition Attendance System"
    consecutive_read_failures = 0
    parsed_source = parse_camera_source(camera_source)

    print("\n--- Attendance Mode Active ---")
    print(f"Camera source: {mask_stream_credentials(parsed_source)}")
    print(
        f"Anti-Spoof Liveness: {'ON' if require_liveness else 'OFF'} "
        f"(threshold={liveness_threshold:.2f})"
    )
    print(f"Loaded {len(db)} enrolled profile(s): {', '.join(sorted(db))}")
    print("Controls: Press 'Q' to quit | Press 'R' to re-enroll / add people.")

    stream = ThreadedVideoStream(parsed_source, opener=_open_webcam)
    try:
        while True:
            ret, frame = stream.read(timeout=2.0)
            if not ret or frame is None:
                consecutive_read_failures += 1
                if not is_network_stream(parsed_source) and consecutive_read_failures > 30:
                    print("Error: Camera stopped returning frames.")
                    return "quit"
                cv2.waitKey(10)
                continue
            consecutive_read_failures = 0

            # Detect faces, check anti-spoof liveness, match DB, apply anti-flicker,
            # log attendance to CSV, and draw annotated boxes/HUD.
            detections, _ = process_attendance_frame(
                frame=frame,
                face_app=face_app,
                db=db,
                consecutive_counts=consecutive_counts,
                session_logged=session_logged,
                threshold=threshold,
                consecutive_required=consecutive_required,
                attendance_path=attendance_path,
                liveness_detector=liveness_detector,
                liveness_threshold=liveness_threshold,
                require_liveness=require_liveness,
            )
            annotate_attendance_frame(
                frame=frame,
                detections=detections,
                enrolled_count=len(db),
                marked_count=len(session_logged),
                consecutive_required=consecutive_required,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")) or _window_closed(window_name):
                return "quit"
            if key in (ord("r"), ord("R")):
                return "enroll"
    finally:
        stream.release()
        cv2.destroyAllWindows()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CCTV Face Recognition Attendance System with Anti-Spoofing"
    )
    parser.add_argument(
        "--source",
        default=None,
        help="Camera index (0) or RTSP CCTV URL (defaults to CAMERA_SOURCE env or 0).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=SIMILARITY_THRESHOLD,
        help="Cosine similarity threshold (default: 0.40).",
    )
    parser.add_argument(
        "--consecutive",
        type=int,
        default=CONSECUTIVE_FRAMES_REQUIRED,
        help="Consecutive live frames required to mark attendance (default: 3).",
    )
    parser.add_argument(
        "--liveness-threshold",
        type=float,
        default=LIVENESS_THRESHOLD,
        help="Minimum MiniFASNet real-face probability [0..1] (default: 0.55).",
    )
    parser.add_argument(
        "--det-size",
        type=int,
        default=DETECTION_SIZE[0],
        help="Square SCRFD detection resolution, e.g. 640 or 960 for CCTV (default: 640).",
    )
    parser.add_argument(
        "--disable-liveness",
        action="store_true",
        help="Disable anti-spoofing liveness check (not recommended).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Entry point that loads models and routes between Enroll and Attendance."""
    args = _parse_args(argv)
    camera_source = parse_camera_source(args.source)
    det_dim = max(320, int(args.det_size))
    require_liveness = not bool(args.disable_liveness)

    face_app = create_face_app(det_size=(det_dim, det_dim))
    liveness_detector = create_liveness_detector() if require_liveness else None
    session_logged: set[str] = set()

    db = load_embeddings(EMBEDDINGS_FILE)
    mode = "attendance" if db else "enroll"

    while True:
        if mode == "enroll":
            print("\n=== Enrollment Mode ===")
            while True:
                db = load_embeddings(EMBEDDINGS_FILE)
                if db:
                    print(
                        f"Currently enrolled ({len(db)}): "
                        f"{', '.join(sorted(db))}"
                    )
                    prompt = (
                        "Enter person's name to enroll "
                        "(press Enter for Attendance Mode, or 'Q' to quit): "
                    )
                else:
                    print("No faces enrolled yet. Please enroll at least one person.")
                    prompt = "Enter person's name to enroll (or 'Q' to quit): "

                try:
                    user_input = input(prompt).strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nExiting attendance system.")
                    return

                if user_input.lower() == "q":
                    print("Exiting attendance system.")
                    return

                if not user_input:
                    if db:
                        mode = "attendance"
                        break
                    print("Please enter a valid name before starting attendance.")
                    continue

                try:
                    enroll_person(
                        user_input,
                        face_app=face_app,
                        camera_source=camera_source,
                        liveness_detector=liveness_detector,
                        liveness_threshold=args.liveness_threshold,
                        require_liveness=require_liveness,
                    )
                except RuntimeError as exc:
                    print(f"Error: {exc}")
                    return

        elif mode == "attendance":
            try:
                action = run_attendance(
                    face_app=face_app,
                    logged_names=session_logged,
                    camera_source=camera_source,
                    threshold=args.threshold,
                    consecutive_required=args.consecutive,
                    liveness_detector=liveness_detector,
                    liveness_threshold=args.liveness_threshold,
                    require_liveness=require_liveness,
                )
            except RuntimeError as exc:
                print(f"Error: {exc}")
                return
            if action == "enroll":
                mode = "enroll"
            else:
                print("Attendance session ended.")
                break


if __name__ == "__main__":
    main()
