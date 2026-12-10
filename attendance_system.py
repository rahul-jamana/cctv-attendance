"""Real-time multi-face attendance system using InsightFace (buffalo_sc) and OpenCV.

This self-contained desktop script detects and recognizes multiple faces
simultaneously from a laptop webcam on CPU (via ONNX Runtime), applies
consecutive-frame anti-flicker verification, and logs unique session
attendance entries to ``attendance.csv``.

Testing Instructions
--------------------
1. Install dependencies:
       pip install opencv-python insightface onnxruntime numpy
2. Run:
       python attendance_system.py
3. First run will prompt you to enroll. Follow the on-screen instructions.
4. Once enrolled, the system will automatically enter attendance mode.
5. Test with multiple people (or by re-enrolling the same person under a
   different name to simulate multiple people).

Controls
--------
- Attendance window:
    - Press ``Q`` to quit.
    - Press ``R`` to switch back to Enrollment Mode.
- Enrollment window:
    - Press ``Q`` to cancel the current enrollment capture.
"""

from __future__ import annotations

import csv
import os
import pickle
import sys
from datetime import datetime

import cv2
import numpy as np
from insightface.app import FaceAnalysis

# ---------------------------------------------------------------------------
# Configuration Constants
# ---------------------------------------------------------------------------
EMBEDDINGS_FILE = "embeddings.pkl"
ATTENDANCE_FILE = "attendance.csv"

# InsightFace's lightweight model pack (~30 MB): combines SCRFD face detection
# (det_500m) and MobileFaceNet ArcFace 512-D recognition (w600k_mbf) for CPU.
MODEL_PACK = "buffalo_sc"
DETECTION_SIZE = (640, 640)
WEBCAM_INDEX = 0

# Number of valid face frames averaged per person during enrollment.
# Averaging 15 frames smooths out minor pose/lighting noise into one template.
ENROLL_FRAME_COUNT = 15

# Cosine similarity threshold in [-1.0, 1.0].
# InsightFace ArcFace/MobileFaceNet embeddings are trained with angular margin
# loss on a unit hypersphere, so cosine similarity is the standard metric.
# For buffalo_sc, ~0.40 balances false accepts vs. false rejects on webcams:
# raise toward 0.50 for stricter matching, or lower toward 0.35 in dim light.
SIMILARITY_THRESHOLD = 0.40

# Anti-flicker guard: a recognized identity must appear in this many
# consecutive frames before attendance is marked in attendance.csv.
# This filters out single-frame motion blur or brief false-positive spikes.
CONSECUTIVE_FRAMES_REQUIRED = 3


def create_face_app() -> FaceAnalysis:
    """Initialize and prepare the InsightFace buffalo_sc CPU pipeline."""
    print(
        f"Loading InsightFace '{MODEL_PACK}' on CPU "
        "(first run downloads ~30 MB)..."
    )
    # Explicitly request CPUExecutionProvider so ONNX Runtime runs cleanly on
    # standard laptops without GPU/CUDA drivers.
    face_app = FaceAnalysis(
        name=MODEL_PACK,
        providers=["CPUExecutionProvider"],
    )
    # ctx_id=-1 enforces CPU mode; det_size=(640, 640) gives reliable detection
    # across multiple faces at typical laptop webcam distances.
    face_app.prepare(ctx_id=-1, det_size=DETECTION_SIZE)
    return face_app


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


def _open_webcam(index: int = WEBCAM_INDEX) -> cv2.VideoCapture:
    """Open the laptop webcam and verify the stream is available."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Unable to open webcam at index {index}. "
            "Check camera permissions and close other apps using the camera."
        )
    return cap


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

    return {
        str(name): np.asarray(emb, dtype=np.float32).flatten()
        for name, emb in data.items()
    }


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


def process_attendance_frame(
    frame: np.ndarray,
    face_app: FaceAnalysis,
    db: dict[str, np.ndarray],
    consecutive_counts: dict[str, int],
    session_logged: set[str],
    threshold: float = SIMILARITY_THRESHOLD,
    consecutive_required: int = CONSECUTIVE_FRAMES_REQUIRED,
    attendance_path: str = ATTENDANCE_FILE,
) -> tuple[list[dict[str, object]], list[str]]:
    """Detect all faces in a frame, apply anti-flicker, and log attendance.

    Returns ``(detections, newly_marked_entries)`` where each detection dict
    contains ``bbox``, ``name``, ``score``, ``streak``, and ``marked``.
    """
    faces = face_app.get(frame)
    frame_recognized_names: set[str] = set()
    raw_detections: list[tuple[tuple[int, int, int, int], str, float]] = []

    if faces:
        for face in faces:
            emb = _extract_embedding(face)
            if emb is None:
                continue
            matched_name, best_score = _find_best_match(emb, db, threshold)
            if matched_name != "Unknown":
                frame_recognized_names.add(matched_name)
            raw_detections.append(
                (_clamp_bbox(face.bbox, frame.shape), matched_name, best_score)
            )

    # Anti-flicker consecutive-frame logic: increment streaks for names seen in
    # this frame, and reset streaks to 0 for any absent name.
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
    for bbox, matched_name, score in raw_detections:
        detections.append(
            {
                "bbox": bbox,
                "name": matched_name,
                "score": round(float(score), 4),
                "streak": consecutive_counts.get(matched_name, 0)
                if matched_name != "Unknown"
                else 0,
                "marked": matched_name in session_logged,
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
    """Draw recognition bounding boxes, status labels, and HUD on ``frame``."""
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]  # type: ignore[misc]
        matched_name = str(det["name"])
        score = float(det["score"])  # type: ignore[arg-type]
        streak = int(det["streak"])  # type: ignore[arg-type]
        marked = bool(det["marked"])

        if matched_name == "Unknown":
            color = (0, 0, 255)
            label = f"Unknown ({score:.2f})"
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
) -> bool:
    """Capture 10-15 webcam frames for ``name`` and save their average template.

    For each captured frame, detects all faces, picks the largest face (assuming
    the person being enrolled is closest to the camera), and collects its 512-D
    embedding. Once ``target_frames`` samples are gathered, the vectors are
    averaged, re-normalized to unit length, and stored in ``embeddings.pkl``.
    """
    clean_name = name.strip()
    if not clean_name:
        print("Name cannot be empty. Enrollment cancelled.")
        return False

    if face_app is None:
        face_app = create_face_app()

    window_name = "Face Enrollment (Press 'Q' to cancel)"
    captured_embeddings: list[np.ndarray] = []
    consecutive_read_failures = 0

    print(
        f"\nStarting enrollment for '{clean_name}'. "
        f"Look at the webcam until {target_frames} frames are captured..."
    )

    cap = _open_webcam(WEBCAM_INDEX)
    try:
        while len(captured_embeddings) < target_frames:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_read_failures += 1
                if consecutive_read_failures > 30:
                    print("Error: Webcam stopped returning frames.")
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
                emb = _extract_embedding(largest_face)

                if emb is not None:
                    captured_embeddings.append(emb)
                    x1, y1, x2, y2 = _clamp_bbox(
                        largest_face.bbox, display_frame.shape
                    )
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
) -> str:
    """Run the real-time multi-face webcam attendance loop.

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

    # Track names already written to attendance.csv during this session so the
    # same person is never logged twice in one run.
    session_logged = logged_names if logged_names is not None else set()

    # Per-name consecutive-frame counter for anti-flicker verification.
    # Tracking streaks per name (rather than one global variable) ensures
    # multiple simultaneous faces never interfere with each other's counts.
    consecutive_counts: dict[str, int] = {}

    window_name = "Face Recognition Attendance System"
    consecutive_read_failures = 0

    print("\n--- Attendance Mode Active ---")
    print(f"Loaded {len(db)} enrolled profile(s): {', '.join(sorted(db))}")
    print("Controls: Press 'Q' to quit | Press 'R' to re-enroll / add people.")

    cap = _open_webcam(WEBCAM_INDEX)
    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_read_failures += 1
                if consecutive_read_failures > 30:
                    print("Error: Webcam stopped returning frames.")
                    return "quit"
                cv2.waitKey(10)
                continue
            consecutive_read_failures = 0

            # Step 1-7: Detect faces, match against DB, apply anti-flicker,
            # log attendance to CSV, and draw annotated boxes/HUD.
            detections, _ = process_attendance_frame(
                frame=frame,
                face_app=face_app,
                db=db,
                consecutive_counts=consecutive_counts,
                session_logged=session_logged,
                threshold=SIMILARITY_THRESHOLD,
                consecutive_required=CONSECUTIVE_FRAMES_REQUIRED,
                attendance_path=attendance_path,
            )
            annotate_attendance_frame(
                frame=frame,
                detections=detections,
                enrolled_count=len(db),
                marked_count=len(session_logged),
                consecutive_required=CONSECUTIVE_FRAMES_REQUIRED,
            )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")) or _window_closed(window_name):
                return "quit"
            if key in (ord("r"), ord("R")):
                return "enroll"
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    """Entry point that loads embeddings and routes between Enroll and Attendance."""
    face_app = create_face_app()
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
                    enroll_person(user_input, face_app=face_app)
                except RuntimeError as exc:
                    print(f"Error: {exc}")
                    return

        elif mode == "attendance":
            try:
                action = run_attendance(
                    face_app=face_app,
                    logged_names=session_logged,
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
