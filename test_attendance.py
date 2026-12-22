"""Automated tests for anti-spoofing (no proxy attendance), RTSP CCTV, and Web API."""

from __future__ import annotations

import csv
import os
import tempfile
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

import attendance_system as core
import web_app


def _make_dummy_jpeg_bytes(width: int = 320, height: int = 240) -> bytes:
    """Create a valid in-memory JPEG image buffer."""
    img = np.zeros((height, width, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def _authed_client() -> TestClient:
    """Return a TestClient pre-authenticated with the active site PIN cookie."""
    cookies = {}
    if web_app.SITE_PIN:
        cookies[web_app.PIN_COOKIE_NAME] = web_app._expected_pin_cookie(
            web_app.SITE_PIN
        )
    return TestClient(web_app.app, cookies=cookies)


def _unit_vec(seed: int, dim: int = 512) -> np.ndarray:
    """Create a deterministic L2-normalized 512-D embedding vector."""
    rng = np.random.default_rng(seed)
    vec = rng.normal(size=dim).astype(np.float32)
    return (vec / np.linalg.norm(vec)).astype(np.float32)


class _FakeFace:
    """Minimal InsightFace Face stub for deterministic frame-pipeline tests."""

    def __init__(self, bbox: list[float], embedding: np.ndarray) -> None:
        self.bbox = np.array(bbox, dtype=np.float32)
        self.normed_embedding = embedding


class _FakeFaceApp:
    """Stub FaceAnalysis returning configured faces per frame."""

    def __init__(self, faces_fn) -> None:
        self._faces_fn = faces_fn

    def get(self, frame: np.ndarray):
        return self._faces_fn(frame)


class _StubLivenessDetector:
    """Stub anti-spoof detector mapping face bboxes to liveness predictions."""

    def __init__(self, predict_fn) -> None:
        self._predict_fn = predict_fn

    def predict(self, frame: np.ndarray, bbox_xyxy, threshold: float = 0.55):
        return self._predict_fn(frame, bbox_xyxy, threshold)


class TestCameraAndRtspHelpers(unittest.TestCase):
    """Tests for camera source parsing, credential masking, and RTSP threading."""

    def test_parse_camera_source_and_network_detection(self) -> None:
        self.assertEqual(core.parse_camera_source(None), 0)
        self.assertEqual(core.parse_camera_source(""), 0)
        self.assertEqual(core.parse_camera_source("0"), 0)
        self.assertEqual(core.parse_camera_source("2"), 2)
        self.assertEqual(core.parse_camera_source(1), 1)
        self.assertEqual(
            core.parse_camera_source("rtsp://admin:bec@2020@192.168.1.70:554/Streaming/Channels/101"),
            "rtsp://admin:bec%402020@192.168.1.70:554/Streaming/Channels/101",
        )
        self.assertEqual(
            core.parse_camera_source("rtsp://admin:Ayush#2026@192.168.1.4:554/Streaming/Channels/101"),
            "rtsp://admin:Ayush%232026@192.168.1.4:554/Streaming/Channels/101",
        )

        rtsp_url = "rtsp://admin:SuperSecret@192.168.1.50:554/Streaming/Channels/101"
        self.assertEqual(core.parse_camera_source(rtsp_url), rtsp_url)
        self.assertTrue(core.is_network_stream(rtsp_url))
        self.assertFalse(core.is_network_stream(0))
        self.assertFalse(core.is_network_stream("video.mp4"))

        masked = core.mask_stream_credentials(rtsp_url)
        self.assertNotIn("SuperSecret", masked)
        self.assertIn("admin:***@192.168.1.50:554", masked)

        merged = core.merge_masked_camera_source(
            "rtsp://admin:***@192.168.1.50:554/Streaming/Channels/102",
            rtsp_url,
        )
        self.assertEqual(
            merged,
            "rtsp://admin:SuperSecret@192.168.1.50:554/Streaming/Channels/102",
        )
        self.assertEqual(
            core._hikvision_snapshot_url(rtsp_url),
            "http://admin:SuperSecret@192.168.1.50/ISAPI/Streaming/channels/101/picture",
        )

    def test_threaded_video_stream_reads_latest_and_reconnects(self) -> None:
        class _MockCap:
            def __init__(self, seq_start: int, fail_after: int | None = None) -> None:
                self.seq = seq_start
                self.fail_after = fail_after
                self.calls = 0
                self.released = False

            def isOpened(self) -> bool:
                return True

            def set(self, _prop: int, _val: float) -> bool:
                return True

            def read(self):
                self.calls += 1
                if self.fail_after is not None and self.calls > self.fail_after:
                    return False, None
                self.seq += 1
                frame = np.full((60, 80, 3), self.seq % 250, dtype=np.uint8)
                time.sleep(0.005)
                return True, frame

            def release(self) -> None:
                self.released = True

        opened_caps: list[_MockCap] = []

        def fake_opener(_src):
            idx = len(opened_caps)
            cap = _MockCap(
                seq_start=idx * 100,
                fail_after=3 if idx == 0 else None,
            )
            opened_caps.append(cap)
            return cap

        stream = core.ThreadedVideoStream(
            "rtsp://user:pass@192.168.1.10:554/stream1",
            opener=fake_opener,
        )
        try:
            # Wait briefly for first cap to fail after 3 reads and reconnect.
            deadline = time.monotonic() + 3.0
            latest_val = 0
            while time.monotonic() < deadline:
                ok, frame = stream.read(timeout=0.3)
                if ok and frame is not None:
                    latest_val = int(frame[0, 0, 0])
                    if len(opened_caps) >= 2 and latest_val >= 101:
                        break
            self.assertGreaterEqual(len(opened_caps), 2)
            self.assertGreaterEqual(latest_val, 101)
            self.assertTrue(opened_caps[0].released)
        finally:
            stream.release()


class TestLivenessAndAntiProxyPipeline(unittest.TestCase):
    """Tests ensuring mobile-phone and photo spoofs never mark attendance."""

    def test_real_minifasnet_onnx_models_load_and_handle_edge_bboxes(self) -> None:
        detector = core.create_liveness_detector()
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        res = detector.predict(frame, [80, 40, 200, 180], threshold=0.55)
        self.assertIn("is_real", res)
        self.assertIn("liveness_score", res)
        self.assertGreaterEqual(float(res["liveness_score"]), 0.0)
        self.assertLessEqual(float(res["liveness_score"]), 1.0)

        # Edge-case: out-of-bounds / degenerate bbox should not crash.
        edge_res = detector.predict(frame, [-20, -10, 5, 5], threshold=0.55)
        self.assertIn("is_real", edge_res)

        empty_res = detector.predict(np.zeros((0, 0, 3), dtype=np.uint8), [0, 0, 10, 10])
        self.assertFalse(bool(empty_res["is_real"]))
        self.assertEqual(empty_res["spoof_type"], "Invalid Crop")

    def test_mobile_phone_proxy_blocked_even_with_100pct_face_match(self) -> None:
        alice_emb = _unit_vec(1)
        db = {"Alice": alice_emb}
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face_app = _FakeFaceApp(lambda _f: [_FakeFace([100, 100, 250, 280], alice_emb)])
        spoof_liveness = _StubLivenessDetector(
            lambda _f, _b, _t: {
                "is_real": False,
                "liveness_score": 0.015,
                "spoof_type": "Screen/Replay",
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "attendance.csv")
            counts: dict[str, int] = {}
            logged: set[str] = set()
            spoof_events: list[dict[str, object]] = []

            for _ in range(10):
                dets, newly_marked = core.process_attendance_frame(
                    frame=frame,
                    face_app=face_app,  # type: ignore[arg-type]
                    db=db,
                    consecutive_counts=counts,
                    session_logged=logged,
                    threshold=0.40,
                    consecutive_required=3,
                    attendance_path=csv_path,
                    liveness_detector=spoof_liveness,
                    liveness_threshold=0.55,
                    require_liveness=True,
                    spoof_events=spoof_events,
                )
                self.assertEqual(newly_marked, [])
                self.assertEqual(len(dets), 1)
                self.assertTrue(dets[0]["spoof"])
                self.assertFalse(dets[0]["is_real"])
                self.assertFalse(dets[0]["marked"])
                self.assertEqual(dets[0]["streak"], 0)
                self.assertEqual(dets[0]["spoof_type"], "Screen/Replay")

            self.assertEqual(logged, set())
            self.assertEqual(counts.get("Alice", 0), 0)
            self.assertFalse(os.path.exists(csv_path))
            self.assertEqual(len(spoof_events), 10)
            self.assertEqual(spoof_events[0]["attempted_name"], "Alice")

    def test_spoof_frame_resets_consecutive_streak(self) -> None:
        alice_emb = _unit_vec(2)
        db = {"Alice": alice_emb}
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        face_app = _FakeFaceApp(lambda _f: [_FakeFace([100, 100, 250, 280], alice_emb)])
        live_flag = {"real": True}
        liveness = _StubLivenessDetector(
            lambda _f, _b, _t: {
                "is_real": live_flag["real"],
                "liveness_score": 0.99 if live_flag["real"] else 0.03,
                "spoof_type": "Real" if live_flag["real"] else "Screen/Replay",
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "attendance.csv")
            counts: dict[str, int] = {}
            logged: set[str] = set()

            # 2 live frames -> streak 2/3
            for expected_streak in (1, 2):
                dets, marked = core.process_attendance_frame(
                    frame, face_app, db, counts, logged,  # type: ignore[arg-type]
                    consecutive_required=3, attendance_path=csv_path,
                    liveness_detector=liveness, require_liveness=True,
                )
                self.assertEqual(marked, [])
                self.assertEqual(dets[0]["streak"], expected_streak)

            # Frame 3 is a spoof -> must reset streak back to 0!
            live_flag["real"] = False
            dets, marked = core.process_attendance_frame(
                frame, face_app, db, counts, logged,  # type: ignore[arg-type]
                consecutive_required=3, attendance_path=csv_path,
                liveness_detector=liveness, require_liveness=True,
            )
            self.assertEqual(marked, [])
            self.assertEqual(counts["Alice"], 0)
            self.assertTrue(dets[0]["spoof"])

            # Now 3 live frames in a row -> marks Alice exactly once.
            live_flag["real"] = True
            for idx in range(3):
                dets, marked = core.process_attendance_frame(
                    frame, face_app, db, counts, logged,  # type: ignore[arg-type]
                    consecutive_required=3, attendance_path=csv_path,
                    liveness_detector=liveness, require_liveness=True,
                )
                if idx < 2:
                    self.assertEqual(marked, [])
                else:
                    self.assertEqual(marked, ["Alice"])

            self.assertEqual(logged, {"Alice"})
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["Name"], "Alice")

    def test_simultaneous_real_person_and_mobile_spoof(self) -> None:
        alice_emb = _unit_vec(10)
        bob_emb = _unit_vec(20)
        db = {"Alice": alice_emb, "Bob": bob_emb}
        frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Left side: real Alice; Right side: mobile-phone photo of Bob.
        face_app = _FakeFaceApp(
            lambda _f: [
                _FakeFace([40, 80, 180, 260], alice_emb),
                _FakeFace([360, 80, 500, 260], bob_emb),
            ]
        )
        liveness = _StubLivenessDetector(
            lambda _f, bbox, _t: (
                {"is_real": True, "liveness_score": 0.98, "spoof_type": "Real"}
                if float(bbox[0]) < 250
                else {
                    "is_real": False,
                    "liveness_score": 0.02,
                    "spoof_type": "Screen/Replay",
                }
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = os.path.join(tmp, "attendance.csv")
            counts: dict[str, int] = {}
            logged: set[str] = set()

            for _ in range(3):
                dets, _ = core.process_attendance_frame(
                    frame, face_app, db, counts, logged,  # type: ignore[arg-type]
                    consecutive_required=3, attendance_path=csv_path,
                    liveness_detector=liveness, require_liveness=True,
                )

            self.assertEqual(logged, {"Alice"})
            self.assertEqual(counts.get("Bob", 0), 0)
            bob_det = next(d for d in dets if d["name"] == "Bob")
            self.assertTrue(bob_det["spoof"])
            self.assertFalse(bob_det["marked"])

            # Verify annotation draws SPOOF warning without crashing.
            core.annotate_attendance_frame(frame, dets, enrolled_count=2, marked_count=1)

            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["Name"] for r in rows], ["Alice"])

    def test_enroll_person_rejects_spoof_frames(self) -> None:
        alice_emb = _unit_vec(30)
        frame_seq = {"i": 0}

        class _FakeCap:
            def isOpened(self) -> bool:
                return True

            def set(self, _p: int, _v: float) -> bool:
                return True

            def read(self):
                frame_seq["i"] += 1
                return True, np.full((240, 320, 3), frame_seq["i"] % 255, dtype=np.uint8)

            def release(self) -> None:
                pass

        face_app = _FakeFaceApp(lambda _f: [_FakeFace([50, 40, 180, 190], alice_emb)])
        # First 2 frames are spoofs, next 3 frames are real.
        liveness = _StubLivenessDetector(
            lambda _f, _b, _t: (
                {"is_real": False, "liveness_score": 0.04, "spoof_type": "Photo/Print"}
                if frame_seq["i"] <= 2
                else {"is_real": True, "liveness_score": 0.99, "spoof_type": "Real"}
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            emb_path = os.path.join(tmp, "embeddings.pkl")
            with (
                patch.object(core, "_open_webcam", return_value=_FakeCap()),
                patch.object(core.cv2, "imshow"),
                patch.object(core.cv2, "destroyAllWindows"),
                patch.object(core.cv2, "waitKey", return_value=255),
                patch.object(core, "_window_closed", return_value=False),
            ):
                ok = core.enroll_person(
                    "Alice",
                    face_app=face_app,  # type: ignore[arg-type]
                    embeddings_path=emb_path,
                    target_frames=3,
                    liveness_detector=liveness,
                    require_liveness=True,
                )

            self.assertTrue(ok)
            self.assertEqual(frame_seq["i"], 5)  # 2 rejected spoofs + 3 real frames
            db = core.load_embeddings(emb_path)
            self.assertIn("Alice", db)

    def test_run_attendance_desktop_loop_blocks_spoof_then_marks_real(self) -> None:
        alice_emb = _unit_vec(41)
        frame_seq = {"i": 0}

        class _FakeCap:
            def isOpened(self) -> bool:
                return True

            def set(self, _p: int, _v: float) -> bool:
                return True

            def read(self):
                frame_seq["i"] += 1
                time.sleep(0.01)
                return True, np.full((240, 320, 3), frame_seq["i"] % 250, dtype=np.uint8)

            def release(self) -> None:
                pass

        face_app = _FakeFaceApp(lambda _f: [_FakeFace([50, 40, 180, 190], alice_emb)])
        # First 4 frames spoof, subsequent frames real.
        liveness = _StubLivenessDetector(
            lambda _f, _b, _t: (
                {"is_real": False, "liveness_score": 0.02, "spoof_type": "Screen/Replay"}
                if frame_seq["i"] <= 4
                else {"is_real": True, "liveness_score": 0.99, "spoof_type": "Real"}
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            emb_path = os.path.join(tmp, "embeddings.pkl")
            csv_path = os.path.join(tmp, "attendance.csv")
            core.save_embeddings({"Alice": alice_emb}, emb_path)
            logged: set[str] = set()

            def _wait_key(_delay: int) -> int:
                return ord("q") if "Alice" in logged else 255

            with (
                patch.object(core, "_open_webcam", return_value=_FakeCap()),
                patch.object(core.cv2, "imshow"),
                patch.object(core.cv2, "destroyAllWindows"),
                patch.object(core.cv2, "waitKey", side_effect=_wait_key),
                patch.object(core, "_window_closed", return_value=False),
            ):
                action = core.run_attendance(
                    face_app=face_app,  # type: ignore[arg-type]
                    logged_names=logged,
                    embeddings_path=emb_path,
                    attendance_path=csv_path,
                    consecutive_required=2,
                    liveness_detector=liveness,
                    require_liveness=True,
                )

            self.assertEqual(action, "quit")
            self.assertEqual(logged, {"Alice"})
            with open(csv_path, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["Name"], "Alice")

    def test_cli_args_parsing(self) -> None:
        args = core._parse_args(
            [
                "--source",
                "rtsp://user:pw@10.0.0.5:554/stream1",
                "--threshold",
                "0.45",
                "--consecutive",
                "4",
                "--liveness-threshold",
                "0.65",
                "--det-size",
                "960",
            ]
        )
        self.assertEqual(args.source, "rtsp://user:pw@10.0.0.5:554/stream1")
        self.assertAlmostEqual(args.threshold, 0.45)
        self.assertEqual(args.consecutive, 4)
        self.assertAlmostEqual(args.liveness_threshold, 0.65)
        self.assertEqual(args.det_size, 960)
        self.assertFalse(args.disable_liveness)


class TestWebDashboardApiAntiProxy(unittest.TestCase):
    """End-to-end FastAPI TestClient checks for web dashboard anti-spoofing."""

    def test_web_api_blocks_spoof_enrollment_and_proxy_attendance(self) -> None:
        alice_emb = _unit_vec(99)
        mode_flag = {"real": False}
        fake_face_app = _FakeFaceApp(
            lambda _f: [_FakeFace([60, 40, 200, 210], alice_emb)]
        )
        fake_liveness = _StubLivenessDetector(
            lambda _f, _b, _t: {
                "is_real": mode_flag["real"],
                "liveness_score": 0.99 if mode_flag["real"] else 0.01,
                "spoof_type": "Real" if mode_flag["real"] else "Screen/Replay",
            }
        )
        jpg_bytes = _make_dummy_jpeg_bytes()

        with tempfile.TemporaryDirectory() as tmp:
            temp_state = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
            )
            temp_state.face_app = fake_face_app
            temp_state.liveness_detector = fake_liveness

            with patch.object(web_app, "state", temp_state):
                client = _authed_client()

                # 1. Verify initial state and credential masking on RTSP settings.
                res = client.get("/api/state")
                self.assertEqual(res.status_code, 200)
                self.assertTrue(res.json()["liveness_enabled"])

                res = client.post(
                    "/api/settings",
                    json={
                        "threshold": 0.42,
                        "consecutive_required": 3,
                        "liveness_enabled": True,
                        "liveness_threshold": 0.55,
                        "camera_source": "rtsp://admin:pass123@192.168.1.50:554/ch1",
                    },
                )
                self.assertEqual(res.status_code, 200)
                self.assertNotIn("pass123", res.json()["camera_source"])
                self.assertIn("admin:***@192.168.1.50:554", res.json()["camera_source"])

                # 2. Live enrollment must block a mobile spoof frame!
                mode_flag["real"] = False
                res = client.post(
                    "/api/enroll/frame",
                    data={"name": "Alice", "target_frames": "1", "reset": "true", "check_liveness": "true"},
                    files={"file": ("spoof.jpg", jpg_bytes, "image/jpeg")},
                )
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["status"], "spoof_detected")
                self.assertEqual(client.get("/api/state").json()["enrolled"], [])

                # 3. Real face enrollment succeeds.
                mode_flag["real"] = True
                res = client.post(
                    "/api/enroll/frame",
                    data={"name": "Alice", "target_frames": "2", "reset": "true", "check_liveness": "true"},
                    files={"file": ("real1.jpg", jpg_bytes, "image/jpeg")},
                )
                self.assertEqual(res.json()["status"], "capturing")
                res = client.post(
                    "/api/enroll/frame",
                    data={"name": "Alice", "target_frames": "2", "reset": "false", "check_liveness": "true"},
                    files={"file": ("real2.jpg", jpg_bytes, "image/jpeg")},
                )
                self.assertEqual(res.json()["status"], "complete")
                self.assertEqual(res.json()["enrolled"], ["Alice"])

                # 4. Mobile proxy attendance must be blocked across repeated frames!
                mode_flag["real"] = False
                for _ in range(5):
                    res = client.post(
                        "/api/attendance/frame",
                        files={"file": ("phone_proxy.jpg", jpg_bytes, "image/jpeg")},
                    )
                    body = res.json()
                    self.assertEqual(body["newly_marked"], [])
                    self.assertEqual(body["attendance_rows"], [])
                    self.assertTrue(body["detections"][0]["spoof"])
                    self.assertEqual(body["detections"][0]["streak"], 0)
                    self.assertGreater(body["spoof_blocked_count"], 0)

                # 5. Real live Alice across 3 frames marks attendance cleanly.
                mode_flag["real"] = True
                for i in range(3):
                    res = client.post(
                        "/api/attendance/frame",
                        files={"file": (f"live_{i}.jpg", jpg_bytes, "image/jpeg")},
                    )
                body = res.json()
                self.assertEqual(body["newly_marked"], ["Alice"])
                self.assertEqual(len(body["attendance_rows"]), 1)
                self.assertEqual(body["attendance_rows"][0]["name"], "Alice")

                # 6. CSV download and reset work cleanly.
                csv_res = client.get("/api/attendance/csv")
                self.assertEqual(csv_res.status_code, 200)
                self.assertIn("Alice", csv_res.text)

                reset_res = client.post("/api/session/reset?clear_csv=true")
                self.assertEqual(reset_res.json()["spoof_blocked_count"], 0)
                self.assertEqual(reset_res.json()["attendance_rows"], [])

    def test_web_server_mjpeg_stream_blocks_spoof_frames(self) -> None:
        alice_emb = _unit_vec(77)

        class _FakeCap:
            def isOpened(self) -> bool:
                return True

            def set(self, _p: int, _v: float) -> bool:
                return True

            def read(self):
                time.sleep(0.01)
                return True, np.zeros((240, 320, 3), dtype=np.uint8)

            def release(self) -> None:
                pass

        fake_face_app = _FakeFaceApp(
            lambda _f: [_FakeFace([60, 40, 180, 190], alice_emb)]
        )
        fake_liveness = _StubLivenessDetector(
            lambda _f, _b, _t: {
                "is_real": False,
                "liveness_score": 0.02,
                "spoof_type": "Screen/Replay",
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            temp_state = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
            )
            core.save_embeddings({"Alice": alice_emb}, temp_state.embeddings_path)
            temp_state.face_app = fake_face_app
            temp_state.liveness_detector = fake_liveness

            with (
                patch.object(web_app, "state", temp_state),
                patch.object(core, "_open_webcam", return_value=_FakeCap()),
            ):
                gen = web_app._server_mjpeg_generator("attendance", "", 15, "0")
                chunks = [next(gen) for _ in range(3)]
                temp_state.server_cam_stop.set()
                gen.close()

            self.assertTrue(all(b"--frame" in c for c in chunks))
            self.assertEqual(temp_state.session_logged, set())
            self.assertGreaterEqual(temp_state.spoof_blocked_count, 1)
            self.assertFalse(os.path.exists(temp_state.attendance_path))

    def test_register_page_and_navigation_routes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            temp_state = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
            )
            with patch.object(web_app, "state", temp_state):
                client = _authed_client()

                res_home = client.get("/")
                self.assertEqual(res_home.status_code, 200)
                self.assertIn('href="/register"', res_home.text)

                res_reg = client.get("/register")
                self.assertEqual(res_reg.status_code, 200)
                self.assertIn("Face Registration", res_reg.text)
                self.assertIn('id="enrollName"', res_reg.text)
                self.assertIn("/api/enroll/frame", res_reg.text)
                self.assertIn('href="/"', res_reg.text)

    def test_settings_json_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings_file = os.path.join(tmp, "settings.json")
            st1 = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=settings_file,
            )
            with patch.object(web_app, "state", st1):
                client = _authed_client()
                res = client.post(
                    "/api/settings",
                    json={
                        "threshold": 0.44,
                        "consecutive_required": 2,
                        "liveness_enabled": True,
                        "liveness_threshold": 0.48,
                        "camera_source": "rtsp://admin:bec@2020@192.168.1.70:554/Streaming/Channels/101",
                    },
                )
                self.assertEqual(res.status_code, 200)

            st2 = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=settings_file,
            )
            self.assertAlmostEqual(st2.threshold, 0.44)
            self.assertEqual(st2.consecutive_required, 2)
            self.assertAlmostEqual(st2.liveness_threshold, 0.48)
            self.assertEqual(
                st2.camera_source,
                "rtsp://admin:bec%402020@192.168.1.70:554/Streaming/Channels/101",
            )

    def test_det_size_providers_and_reboot_validation(self) -> None:
        providers, ctx_id = core.get_execution_providers()
        self.assertIn("CPUExecutionProvider", providers)
        self.assertIn(ctx_id, (-1, 0))

        with tempfile.TemporaryDirectory() as tmp:
            settings_file = os.path.join(tmp, "settings.json")
            st = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=settings_file,
            )
            st.camera_source = 0
            with patch.object(web_app, "state", st):
                client = _authed_client()
                res = client.post(
                    "/api/settings",
                    json={"threshold": 0.40, "consecutive_required": 3, "det_size": 640},
                )
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["det_size"], 640)

                res_long = client.post(
                    "/api/settings",
                    json={"threshold": 0.40, "consecutive_required": 3, "det_size": 1280},
                )
                self.assertEqual(res_long.status_code, 200)
                self.assertEqual(res_long.json()["det_size"], 1280)

                reboot_res = client.post("/api/camera/reboot")
                self.assertEqual(reboot_res.status_code, 400)

    def test_distant_small_face_18px_is_processed(self) -> None:
        emb = _unit_vec(7)
        fake_app = _FakeFaceApp(lambda _f: [_FakeFace([100, 100, 118, 118], emb)])
        fake_live = _StubLivenessDetector(
            lambda _f, _b, _t: {
                "is_real": True,
                "liveness_score": 0.91,
                "spoof_type": "Real",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            att_csv = os.path.join(tmp, "attendance.csv")
            dets, marked = core.process_attendance_frame(
                frame=np.zeros((720, 1280, 3), dtype=np.uint8),
                face_app=fake_app,
                db={"Alice": emb},
                consecutive_counts={},
                session_logged=set(),
                threshold=0.40,
                consecutive_required=1,
                attendance_path=att_csv,
                liveness_detector=fake_live,
                require_liveness=True,
            )
            self.assertEqual(len(dets), 1)
            self.assertEqual(dets[0]["name"], "Alice")
            self.assertEqual(marked, ["Alice"])

    def test_cctv_adaptive_liveness_threshold_scales_for_distant_faces(self) -> None:
        self.assertAlmostEqual(
            core._effective_liveness_threshold((0, 0, 35, 40), 0.45), 0.05
        )
        self.assertAlmostEqual(
            core._effective_liveness_threshold((0, 0, 65, 70), 0.45), 0.20
        )
        self.assertAlmostEqual(
            core._effective_liveness_threshold((0, 0, 140, 160), 0.45), 0.45
        )

    def test_rtsp_digest_header_decodes_and_hashes(self) -> None:
        hdr = core._build_rtsp_digest_header(
            user="admin",
            password="Ayush#2026",
            method="DESCRIBE",
            uri="rtsp://192.168.1.65:554/Streaming/Channels/101",
            realm="IP Camera",
            nonce="abc123",
        )
        self.assertIn('Digest username="admin"', hdr)
        self.assertIn('realm="IP Camera"', hdr)
        self.assertIn('nonce="abc123"', hdr)
        self.assertIn('response="', hdr)

    def test_live_detections_appear_in_api_state_and_html(self) -> None:
        emb = _unit_vec(9)
        fake_app = _FakeFaceApp(lambda _f: [_FakeFace([50, 50, 150, 170], emb)])
        fake_live = _StubLivenessDetector(
            lambda _f, _b, _t: {
                "is_real": True,
                "liveness_score": 0.95,
                "spoof_type": "Real",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            emb_path = os.path.join(tmp, "embeddings.pkl")
            core.save_embeddings({"Jitendra": emb}, emb_path)
            st = web_app.AttendanceWebState(
                embeddings_path=emb_path,
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=os.path.join(tmp, "settings.json"),
            )
            st.face_app = fake_app
            st.liveness_detector = fake_live
            with patch.object(web_app, "state", st):
                client = _authed_client()
                html = client.get("/").text
                self.assertIn("Live Scanned Now", html)

                res = client.post(
                    "/api/attendance/frame",
                    files={"file": ("f.jpg", _make_dummy_jpeg_bytes(), "image/jpeg")},
                )
                self.assertEqual(res.status_code, 200)
                state_res = client.get("/api/state").json()
                self.assertEqual(len(state_res["live_detections"]), 1)
                self.assertEqual(state_res["live_detections"][0]["name"], "Jitendra")

    def test_multi_camera_grid_crud_and_masking(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=os.path.join(tmp, "settings.json"),
            )
            with patch.object(web_app, "state", st):
                client = _authed_client()
                multi_res = client.get("/multi")
                self.assertEqual(multi_res.status_code, 200)
                self.assertIn("Multi-Camera Classroom Grid", multi_res.text)
                self.assertIn("Fullscreen", multi_res.text)

                add_res = client.post(
                    "/api/cameras",
                    json={
                        "name": "D7 - Room 101",
                        "source": "rtsp://admin:Ayush#2026@192.168.1.64:554/Streaming/Channels/101",
                    },
                )
                self.assertEqual(add_res.status_code, 200)
                cams = add_res.json()["cameras"]
                self.assertEqual(len(cams), 1)
                self.assertEqual(cams[0]["name"], "D7 - Room 101")
                self.assertNotIn("Ayush#2026", cams[0]["source"])
                self.assertIn("***", cams[0]["source"])

                del_res = client.delete(f"/api/cameras/{cams[0]['id']}")
                self.assertEqual(del_res.status_code, 200)
                self.assertEqual(del_res.json()["cameras"], [])

    def test_teacher_dashboard_classroom_mapping_and_state(self) -> None:
        self.assertEqual(web_app._classroom_label("D1 - 1st Floor", 0), "Classroom 1")
        self.assertEqual(web_app._classroom_label("D8 - Camera 01", 7), "Classroom 8")

        with tempfile.TemporaryDirectory() as tmp:
            st = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=os.path.join(tmp, "settings.json"),
            )
            st.cameras = [
                {"id": "c1", "name": "D1 - 1st Floor", "source": "0"},
                {"id": "c8", "name": "D8 - Camera 01", "source": "0"},
            ]
            with patch.object(web_app, "state", st):
                client = _authed_client()
                page = client.get("/teacher-dashboard")
                self.assertEqual(page.status_code, 200)
                self.assertIn("Teacher Attendance Dashboard", page.text)
                self.assertIn("Start Attendance", page.text)

                tstate = client.get("/api/teacher/state").json()
                self.assertEqual(
                    [c["classroom"] for c in tstate["classrooms"]],
                    ["Classroom 1", "Classroom 8"],
                )

                stop_res = client.post("/api/teacher/stop", json={"cam_id": "c8"})
                self.assertEqual(stop_res.status_code, 200)

    def test_student_multi_angle_registration_directory_photo_export_and_verify(
        self,
    ) -> None:
        emb = _unit_vec(12)
        fake_app = _FakeFaceApp(lambda _f: [_FakeFace([60, 40, 200, 220], emb)])
        fake_live = _StubLivenessDetector(
            lambda _f, _b, _t: {
                "is_real": True,
                "liveness_score": 0.94,
                "spoof_type": "Real",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            st = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=os.path.join(tmp, "settings.json"),
            )
            st.face_app = fake_app
            st.liveness_detector = fake_live
            st.consecutive_required = 1
            with patch.object(web_app, "state", st):
                client = _authed_client()
                dir_page = client.get("/students")
                self.assertEqual(dir_page.status_code, 200)
                self.assertIn("Students Directory", dir_page.text)

                reg_page = client.get("/register")
                self.assertEqual(reg_page.status_code, 200)
                self.assertIn("enrollRoll", reg_page.text)
                self.assertIn("enrollBranch", reg_page.text)
                self.assertIn("enrollCourse", reg_page.text)

                # 4-angle registration (4 frames in test)
                for idx in range(4):
                    res = client.post(
                        "/api/enroll/frame",
                        data={
                            "name": "Priya Das",
                            "target_frames": "4",
                            "reset": "true" if idx == 0 else "false",
                            "check_liveness": "true",
                            "roll_number": "22CSE101",
                            "dob": "2004-05-14",
                            "hostel_name": "Hostel B",
                            "branch": "CSE",
                            "course": "B.Tech",
                        },
                        files={"file": ("f.jpg", _make_dummy_jpeg_bytes(), "image/jpeg")},
                    )
                    self.assertEqual(res.status_code, 200)
                    payload = res.json()
                self.assertEqual(payload["status"], "complete")

                # Directory JSON + Photo + CSV Export
                slist = client.get("/api/students").json()
                self.assertEqual(slist["summary"]["total"], 1)
                self.assertEqual(slist["summary"]["branches"], ["CSE"])
                self.assertEqual(slist["summary"]["courses"], ["B.Tech"])
                self.assertEqual(slist["summary"]["hostels"], ["Hostel B"])
                student = slist["students"][0]
                self.assertEqual(student["roll_number"], "22CSE101")
                self.assertTrue(student["has_photo"])

                photo_res = client.get("/api/students/Priya%20Das/photo")
                self.assertEqual(photo_res.status_code, 200)
                self.assertEqual(photo_res.headers["content-type"], "image/jpeg")

                csv_res = client.get("/api/students/export")
                self.assertEqual(csv_res.status_code, 200)
                self.assertIn("22CSE101", csv_res.text)
                self.assertIn("Hostel B", csv_res.text)

                # Classroom attendance verification against enrolled template
                att_res = client.post(
                    "/api/attendance/frame",
                    files={"file": ("c.jpg", _make_dummy_jpeg_bytes(), "image/jpeg")},
                ).json()
                self.assertEqual(att_res["newly_marked"], ["Priya Das"])

                # Delete cleans up embedding, metadata, and portrait photo
                del_res = client.delete("/api/enrolled/Priya%20Das")
                self.assertEqual(del_res.status_code, 200)
                self.assertEqual(client.get("/api/students").json()["students"], [])
                self.assertEqual(
                    client.get("/api/students/Priya%20Das/photo").status_code, 404
                )

    def test_student_only_register_page_is_isolated_and_clean(self) -> None:
        client = _authed_client()
        res = client.get("/student-register")
        self.assertEqual(res.status_code, 200)
        self.assertIn("Student Face Registration Form", res.text)
        self.assertIn("sRoll", res.text)
        self.assertIn("sBranch", res.text)
        self.assertIn("sCourse", res.text)
        # Ensure students cannot see admin/CCTV/directory links
        self.assertNotIn("/multi", res.text)
        self.assertNotIn("/teacher-dashboard", res.text)
        self.assertNotIn("/students", res.text)
        self.assertNotIn("rtsp://", res.text)

    def test_duplicate_registration_blocked_by_name_roll_and_face(self) -> None:
        emb = _unit_vec(15)
        fake_app = _FakeFaceApp(lambda _f: [_FakeFace([60, 40, 200, 220], emb)])
        fake_live = _StubLivenessDetector(
            lambda _f, _b, _t: {
                "is_real": True,
                "liveness_score": 0.95,
                "spoof_type": "Real",
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            st = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=os.path.join(tmp, "settings.json"),
            )
            st.face_app = fake_app
            st.liveness_detector = fake_live
            with patch.object(web_app, "state", st):
                client = _authed_client()
                r1 = client.post(
                    "/api/enroll/frame",
                    data={
                        "name": "Rahul",
                        "target_frames": "1",
                        "reset": "true",
                        "roll_number": "22CSE001",
                    },
                    files={"file": ("f.jpg", _make_dummy_jpeg_bytes(), "image/jpeg")},
                ).json()
                self.assertEqual(r1["status"], "complete")

                # 1. Same name blocked
                r_name = client.post(
                    "/api/enroll/frame",
                    data={"name": "rahul", "target_frames": "1", "reset": "true", "roll_number": "22CSE999"},
                    files={"file": ("f.jpg", _make_dummy_jpeg_bytes(), "image/jpeg")},
                ).json()
                self.assertEqual(r_name["status"], "already_registered")

                # 2. Same roll number blocked
                r_roll = client.post(
                    "/api/enroll/frame",
                    data={"name": "Other Name", "target_frames": "1", "reset": "true", "roll_number": "22cse001"},
                    files={"file": ("f.jpg", _make_dummy_jpeg_bytes(), "image/jpeg")},
                ).json()
                self.assertEqual(r_roll["status"], "already_registered")

                # 3. Different name & roll, but same face blocked
                r_face = client.post(
                    "/api/enroll/frame",
                    data={"name": "Fake Duplicate", "target_frames": "1", "reset": "true", "roll_number": "22CSE777"},
                    files={"file": ("f.jpg", _make_dummy_jpeg_bytes(), "image/jpeg")},
                ).json()
                self.assertEqual(r_face["status"], "already_registered")
                self.assertIn("Rahul", r_face["detail"])

    def test_enrollment_rejects_multiple_faces_in_frame(self) -> None:
        emb1 = _unit_vec(21)
        emb2 = _unit_vec(22)
        fake_app = _FakeFaceApp(
            lambda _f: [
                _FakeFace([40, 40, 140, 160], emb1),
                _FakeFace([180, 40, 280, 160], emb2),
            ]
        )
        with tempfile.TemporaryDirectory() as tmp:
            st = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=os.path.join(tmp, "settings.json"),
            )
            st.face_app = fake_app
            with patch.object(web_app, "state", st):
                client = _authed_client()
                res = client.post(
                    "/api/enroll/frame",
                    data={"name": "Solo Student", "target_frames": "4", "reset": "true"},
                    files={"file": ("f.jpg", _make_dummy_jpeg_bytes(), "image/jpeg")},
                ).json()
                self.assertEqual(res["status"], "multiple_faces")
                self.assertEqual(res["captured"], 0)

    def test_google_sheets_sync_all_posts_students_and_attendance(self) -> None:
        captured_payloads: list[dict[str, object]] = []

        def fake_post(url: str, payload: dict[str, object], timeout: float = 6.0):
            captured_payloads.append({"url": url, "payload": payload})
            return True, "HTTP 200"

        with tempfile.TemporaryDirectory() as tmp:
            st = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=os.path.join(tmp, "settings.json"),
            )
            core.save_students_db(
                {
                    "Rahul": {
                        "name": "Rahul",
                        "roll_number": "22CSE001",
                        "dob": "2004-01-01",
                        "hostel_name": "Hostel A",
                        "branch": "Computer Science Engineering",
                        "course": "B.Tech",
                        "angles_captured": "4 Angles",
                        "registered_at": "2026-12-22 12:00:00",
                    }
                },
                st.students_db_path,
            )
            core._log_attendance_csv("Rahul", st.attendance_path)
            with (
                patch.object(web_app, "state", st),
                patch.object(core, "post_to_google_sheet", side_effect=fake_post),
            ):
                client = _authed_client()
                res = client.post(
                    "/api/google_sheets/sync_all",
                    json={"google_sheets_url": "https://script.google.com/macros/s/demo/exec"},
                )
                self.assertEqual(res.status_code, 200)
                self.assertEqual(res.json()["students_count"], 1)
                self.assertEqual(res.json()["attendance_count"], 1)
                self.assertEqual(len(captured_payloads), 1)
                self.assertEqual(captured_payloads[0]["payload"]["type"], "sync_all")

    def test_multi_angle_templates_prevent_dilution_and_match_distant_faces(self) -> None:
        front = _unit_vec(1)
        left = _unit_vec(2)
        right = _unit_vec(3)
        down = _unit_vec(4)
        frames = [front] * 3 + [left] * 3 + [right] * 3 + [down] * 3
        tpl = core.build_multi_angle_templates(frames, group_size=3)
        self.assertIsNotNone(tpl)
        assert tpl is not None
        self.assertEqual(tpl.shape, (4, 512))

        name_front, score_front = core._find_best_match(front, {"StudentA": tpl}, 0.36)
        self.assertEqual(name_front, "StudentA")
        self.assertGreater(score_front, 0.99)

        name_left, score_left = core._find_best_match(left, {"StudentA": tpl}, 0.36)
        self.assertEqual(name_left, "StudentA")
        self.assertGreater(score_left, 0.99)

        # Distant small face threshold relaxes slightly and caps high sliders
        self.assertAlmostEqual(
            core._effective_similarity_threshold((0, 0, 40, 40), 0.36), 0.30
        )
        self.assertLessEqual(
            core._effective_similarity_threshold((0, 0, 40, 40), 0.60), 0.34
        )


class TestSitePinLock(unittest.TestCase):
    """Tests for temporary testing PIN protection across pages and APIs."""

    def test_pin_2005_blocks_unauthenticated_and_unlocks_on_login(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            st = web_app.AttendanceWebState(
                embeddings_path=os.path.join(tmp, "embeddings.pkl"),
                attendance_path=os.path.join(tmp, "attendance.csv"),
                settings_path=os.path.join(tmp, "settings.json"),
            )
            with (
                patch.object(web_app, "state", st),
                patch.object(web_app, "SITE_PIN", "2005"),
            ):
                client = TestClient(web_app.app)

                # Student self-registration page & enroll endpoints are open without PIN
                self.assertEqual(client.get("/student-register").status_code, 200)
                self.assertEqual(client.post("/api/enroll/cancel").status_code, 200)

                # Main dashboards show PIN lock screen without PIN
                for page in ("/", "/students", "/teacher-dashboard", "/register", "/multi"):
                    res = client.get(page)
                    self.assertEqual(res.status_code, 401)
                    self.assertIn("Website Locked (Testing)", res.text)

                # Unauthenticated API calls return 401 JSON
                res = client.get("/api/students")
                self.assertEqual(res.status_code, 401)
                self.assertEqual(res.json()["detail"], "PIN required")

                # Wrong PIN rejected
                bad = client.post("/api/pin-login", json={"pin": "1234"})
                self.assertEqual(bad.status_code, 401)

                # Correct PIN 2005 sets cookie and unlocks all pages & APIs
                ok = client.post("/api/pin-login", json={"pin": "2005"})
                self.assertEqual(ok.status_code, 200)
                self.assertIn(web_app.PIN_COOKIE_NAME, ok.cookies)

                self.assertEqual(client.get("/").status_code, 200)
                self.assertEqual(client.get("/student-register").status_code, 200)
                self.assertEqual(client.get("/api/students").status_code, 200)

                # Logout re-locks access
                out = client.post("/api/pin-logout")
                self.assertEqual(out.status_code, 200)
                self.assertEqual(client.get("/api/students").status_code, 401)


if __name__ == "__main__":
    unittest.main(verbosity=2)
