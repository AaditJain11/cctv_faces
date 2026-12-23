import logging
from logging.handlers import RotatingFileHandler
import math
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import xml.etree.ElementTree as ET

try:
    import winreg
except ImportError:
    winreg = None

# Force TCP transport so RTSP frames do not drop or pixelate over UDP.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, send_file, send_from_directory
import db
import faces

# --- Video ---
VIDEO_SOURCE = "rtsp://localhost:8554/cam1"
CLIP_FILE = "test.mp4"
KNOWN_FOLDER = "known"
DATA_FOLDER = "data"
# Immutable folder name for --live mode so switching back from --upload never reuses data_upload/.
LIVE_DATA_DIR = "data"
DB_PATH = os.path.join(DATA_FOLDER, "app.db")
FACES_FOLDER = os.path.join(DATA_FOLDER, "faces")
FRAMES_FOLDER = os.path.join(DATA_FOLDER, "frames")
# Folder storing torso clothes crops for confirmed Unknown cards.
CLOTHES_FOLDER = os.path.join(DATA_FOLDER, "clothes")
# Folder holding uploaded video, SQLite database, and crops in --upload mode.
UPLOAD_DATA_DIR = "data_upload"
DEFAULT_CLIP_FPS = 30.0
MIN_CLIP_DURATION_SECONDS = 1.0
FPS_REPORT_SECONDS = 1.0
# Print RTSP live-run health (FPS, lag, cards, tracks) once per this many seconds.
STATS_EVERY_SECONDS = 60
READ_WAIT_SECONDS = 0.005
# Seconds to wait for the live worker thread to stop when switching modes.
LIVE_STOP_TIMEOUT_SECONDS = 2.0
# Try D3D11/ANY hardware video decode with CPU fallback (False: CPU FFmpeg is ~3x faster than D3D11 copy-back here).
USE_HW_DECODE = False
# Maximum frames per second encoded for /live preview while viewers are connected.
LIVE_PREVIEW_FPS = 10
# Maximum pixel width of /live preview frames before JPEG encoding (0 keeps full size).
LIVE_PREVIEW_MAX_WIDTH = 640

# --- Reliability ---
# Seconds without a new decoded frame before an active stream is treated as stalled and restarted.
STALL_SECONDS = 10.0
# Initial delay in seconds before trying to reconnect to a dropped camera stream.
RECONNECT_INITIAL_SECONDS = 2.0
# Maximum exponential back-off delay in seconds between reconnect attempts.
RECONNECT_MAX_BACKOFF_SECONDS = 30.0
# OpenCV FFmpeg open/read timeout in milliseconds so dead RTSP connections abort promptly.
RTSP_TIMEOUT_MS = 5000
# Maximum age in days for saved appearance snapshots and inactive Unknown cards.
RETENTION_DAYS = 7
# Maximum allowed active data folder size in gigabytes before deleting oldest items.
DATA_LIMIT_GB = 20.0
# Interval in minutes between automatic age and disk-limit retention passes.
RETENTION_CHECK_MINUTES = 60
# Rotating log filename stored inside the active data folder.
LOG_FILENAME = "app.log"
# Maximum bytes per rotating log file before rolling over.
LOG_MAX_BYTES = 5 * 1024 * 1024
# Number of rotated backup log files kept beside app.log.
LOG_BACKUP_COUNT = 3
# Seconds in one day and one minute for retention math.
SECONDS_PER_DAY = 86400
SECONDS_PER_MINUTE = 60
# Number of bytes per gigabyte for DATA_LIMIT_GB checks.
BYTES_PER_GB = 1024 * 1024 * 1024

# --- Upload ---
# Maximum allowed uploaded video file size in megabytes.
MAX_UPLOAD_MB = 500
# Number of bytes per megabyte for upload size validation.
BYTES_PER_MB = 1024 * 1024
# Allowed uploaded video file extensions.
ALLOWED_EXTENSIONS = ("mp4", "avi", "mov", "mkv", "webm", "m4v")
# Fixed filename for the converted upload served by /clip.
UPLOAD_OUTPUT_NAME = "current.mp4"
# Interval in seconds between upload analysis progress updates.
UPLOAD_PROGRESS_SECONDS = 1.0
# Keyframe interval in seconds when transcoding uploaded videos.
UPLOAD_KEYFRAME_SECONDS = 1
# Video codec and pixel format used by ffmpeg for browser playback.
UPLOAD_VIDEO_CODEC = "libx264"
UPLOAD_PIXEL_FORMAT = "yuv420p"
# Valid source FPS range before falling back to DEFAULT_CLIP_FPS.
MIN_VIDEO_FPS = 1.0
MAX_VIDEO_FPS = 120.0

# --- Faces ---
DETECTOR_MODEL_PATH = os.path.join("models", "face_detection_yunet_2026may.onnx")
RECOGNIZER_MODEL_PATH = os.path.join("models", "face_recognition_sface_2021dec.onnx")
DETECT_SCORE = 0.85
# Maximum width fed to YuNet (INTER_AREA); sources narrower than this are not resized.
DETECT_MAX_WIDTH = 640
# Padding ratio around downscaled boxes for full-resolution landmark refinement (0 disables).
LANDMARK_REFINE_PAD = 0.30
# Only refine landmarks when downscale factor reaches this threshold (640 from 800 needs none).
LANDMARK_REFINE_MIN_SCALE = 1.6
# Number of OpenCV worker threads used for CPU inference (YuNet and SFace).
DNN_THREADS = 4
MIN_FACE_PIXELS = 40

# --- Motion ---
# Width of greyscale thumbnail used for cheap motion gating before YuNet runs.
MOTION_THUMB_WIDTH = 160
# Per-pixel intensity change in thumbnail needed to mark a pixel as moving.
MOTION_PIXEL_DELTA = 25
# Minimum fraction of moving thumbnail pixels required to trigger full-rate detection.
MOTION_MIN_FRACTION = 0.002
# Seconds to keep full-rate detection active after motion stops.
MOTION_HOLD_SECONDS = 2.0
# Interval in seconds for safety-refresh YuNet detection while a scene stays idle.
IDLE_DETECT_EVERY_SECONDS = 1.0
# Changed thumbnail fraction treated as a lighting flash or camera cut to re-calibrate.
GLOBAL_CHANGE_FRACTION = 0.6
GOOD_DETECT_SCORE = 0.9
GOOD_FACE_PIXELS = 60
GOOD_NOSE_OFFSET_RATIO = 0.25
# Relaxed gate for Known-only votes so angled or mid-distance faces still help name Known people.
RELAXED_DETECT_SCORE = 0.80
RELAXED_FACE_PIXELS = 44
RELAXED_NOSE_OFFSET_RATIO = 0.40
MATCH_THRESHOLD = 0.45
# Best Known person must beat the second-best different person by this margin.
MATCH_MARGIN = 0.05
# High-confidence single-frame Known match bypasses waiting for multiple votes.
FAST_KNOWN_SCORE = 0.60
FAST_KNOWN_MARGIN = 0.10
# Fractional margin added around promoted face crops so YuNet re-detects them reliably.
ENROL_CROP_PADDING_RATIO = 0.6
# Maximum padded face photos saved to known/<name>/ when naming an Unknown.
MAX_PROMOTE_SAMPLES = 3
# Minimum side length when padding a fallback thumbnail for known/<name>/.
MIN_PADDED_ENROL_PIXELS = 80
# Maximum allowed character length for a Known person name.
MAX_KNOWN_NAME_LENGTH = 50

# --- Tracking ---
TRACK_IOU_MIN = 0.3
# Analyse one out of every N frames so CPU time stays below real-time video speed.
ANALYSE_EVERY_N_FRAMES = 3
# Drop tracks after this many raw video frames of absence (~0.5s at 30 FPS) regardless of N.
TRACK_MAX_MISSED_FRAMES = 15
# Two usable votes suffice for Known; Unknowns still wait for three strict votes.
KNOWN_VOTES_NEEDED = 2
UNKNOWN_VOTES_NEEDED = 3
# Ignore one-frame detector blips until a track is seen in at least this many frames.
TRACK_MIN_HITS = 2
# Fallback centre-distance (fraction of larger side) and size-ratio bounds when IoU < TRACK_IOU_MIN.
TRACK_CENTRE_DISTANCE = 0.75
TRACK_SIZE_RATIO_MIN = 0.6
TRACK_SIZE_RATIO_MAX = 1.6
# Skip fingerprinting overlapping active tracks because faces may be partly hidden.
OVERLAP_SKIP_IOU = 0.2
# Minimum cosine similarity with a track's current average before adding a new vote.
VOTE_AGREE_MIN = 0.5
# Re-verify decided tracks periodically to catch ID swaps after occlusion.
REVERIFY_EVERY = 15
REVERIFY_MIN = 0.25
REVERIFY_FAILS_NEEDED = 2
# Require this many strict faces before creating a brand-new Unknown card in SQLite.
CONFIRM_GOOD_FACES = 5
# Cap new SFace fingerprints per analysed frame, serving longest-waiting tracks first.
MAX_FINGERPRINTS_PER_FRAME = 4
# Periodically merge duplicate Unknown cards that look alike and were never seen together.
MERGE_EVERY_SECONDS = 30
MERGE_THRESHOLD = 0.60
NEW_APPEARANCE_GAP_SECONDS = 5
# Maximum active face tracks held in memory at once.
MAX_ACTIVE_TRACKS = 32
# Maximum Unknown people kept in the in-memory vectorised lookup matrix.
MAX_IN_MEMORY_UNKNOWNS = 5000
# Maximum recent Unknown people retained in in-memory clothes matching.
MAX_CLOTHES_PEOPLE = 500
# Maximum entries retained in per-frame time caches and pending update queues.
MAX_CACHE_ENTRIES = 2000
# Maximum rows retained in SQLite seen_together table.
MAX_SEEN_TOGETHER_ROWS = 50000
# Most recent Unknowns compared against all Unknowns during periodic 30s merges.
MERGE_RECENT_UNKNOWNS = 200
# Interval in seconds between full all-pairs Unknown merge passes.
NIGHTLY_MERGE_SECONDS = 86400

# --- Unknown people ---
# Near S10a same-person p10 (0.5003) and below Known 0.45; different-person max (0.8067) is a 1-pair outlier.
UNKNOWN_MATCH_THRESHOLD = 0.42
MAX_UNKNOWN_FINGERPRINTS = 5
NEW_LOOK_BELOW = 0.80

# --- Clothes ---
USE_CLOTHES = True
DRAW_TORSO_BOX = False
TORSO_COLOR = (255, 0, 0)
MIN_TORSO_PIXELS = 20
MAX_CLOTHES_FINGERPRINTS = 5
UNKNOWN_WEAK_THRESHOLD = 0.30
CLOTHES_THRESHOLD = 0.90
CLOTHES_MEMORY_SECONDS = 120

# --- Web ---
WEB_HOST = "127.0.0.1"
WEB_PORT = 5000
STREAM_SLEEP_SECONDS = 0.03
KNOWN_COLOR = (0, 255, 0)
UNKNOWN_COLOR = (0, 0, 255)
GREY_COLOR = (128, 128, 128)
FPS_TEXT_COLOR = (0, 255, 0)
BOX_THICKNESS = 2
LABEL_FONT_SCALE = 0.7
FPS_FONT_SCALE = 0.9
FPS_TEXT_POSITION = (10, 30)
MIN_LABEL_Y = 20
LABEL_Y_OFFSET = 8

# --- Measurement ---
GROUNDTRUTH_XML_DIR = os.path.join("D:\\chokepoint", "groundtruth")
CLIP_SEQUENCES = {
    "test.mp4": [
        os.path.join("D:\\chokepoint", "orig", "P2E_S3_C1.1"),
        os.path.join("D:\\chokepoint", "orig", "P2E_S3_C1.2"),
    ],
    "test2.mp4": [
        os.path.join("D:\\chokepoint", "orig", "P2E_S4_C1.1"),
        os.path.join("D:\\chokepoint", "orig", "P2E_S4_C1.2"),
    ],
    "test_crowd.mp4": [
        os.path.join("D:\\chokepoint", "orig", "P2E_S5_C1.1"),
    ],
    "test_crowd3.mp4": [
        os.path.join("D:\\chokepoint", "orig", "P2E_S5_C1.1"),
        os.path.join("D:\\chokepoint", "orig", "P2E_S5_C1.1"),
        os.path.join("D:\\chokepoint", "orig", "P2E_S5_C1.1"),
    ],
    "test3.mp4": [
        os.path.join("D:\\chokepoint", "orig", "P2E_S3_C3.1"),
        os.path.join("D:\\chokepoint", "orig", "P2E_S3_C3.2"),
    ],
    "test4.mp4": [
        os.path.join("D:\\chokepoint", "orig", "P2L_S3_C3.1"),
        os.path.join("D:\\chokepoint", "orig", "P2L_S3_C3.2"),
        os.path.join("D:\\chokepoint", "orig", "P2L_S4_C3.1"),
        os.path.join("D:\\chokepoint", "orig", "P2L_S4_C3.2"),
    ],
}
MEASURE_FPS = 30.0
EXPECTED_KNOWN_COUNT = 15
EYE_DIST_SMALL = 20.0
EYE_DIST_LARGE = 30.0
FALSE_BOXES_PER_FRAMES = 1000.0
MS_PER_SECOND = 1000.0
# Gap in seconds of absence after which a ground-truth person starts a new visit.
VISIT_GAP_SECONDS = 1.0
# Review grid layout for --review visual inspection of Unknown/Known cards and merges.
REVIEW_FOLDER = os.path.join(DATA_FOLDER, "review")
REVIEW_MERGES_FOLDER = os.path.join(REVIEW_FOLDER, "merges")
REVIEW_MAX_CROPS = 12
REVIEW_CROP_SIZE = 96
REVIEW_GRID_COLS = 4
REVIEW_HEADER_HEIGHT = 28

web_app = Flask(__name__)
frame_lock = threading.Lock()
latest_jpeg_bytes = None
active_live_viewers = 0
raw_frame_lock = threading.Lock()
latest_raw_frame = None
latest_raw_time = 0.0
stream_ended = False
active_mode = "choose"
mode_lock = threading.Lock()
live_stop_event = None
live_thread = None
status_lock = threading.Lock()
pending_live_updates = []
live_status = {"state": "idle", "source": VIDEO_SOURCE, "error": ""}
_prof = None
health_every_override = None
_psutil_proc = None
_logger = None
_log_handler = None
health_metrics = {"started_at": 0.0, "fps": 0.0, "analysed_fps": 0.0, "lag": 0.0, "tracks": 0, "reconnects": 0, "stalls": 0, "errors": 0, "last_frame_t": 0.0}

def setup_logger(data_dir):
    """Attach a rotating file logger inside data_dir cleanly."""
    global _logger, _log_handler
    close_logger()
    os.makedirs(data_dir, exist_ok=True)
    _logger = logging.getLogger("cctv_faces")
    _logger.setLevel(logging.INFO)
    _logger.propagate = False
    _log_handler = RotatingFileHandler(os.path.join(data_dir, LOG_FILENAME), maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUP_COUNT, encoding="utf-8")
    _log_handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    _logger.addHandler(_log_handler)

def close_logger():
    """Close any open rotating log file handler safely."""
    global _log_handler
    if _logger is not None and _log_handler is not None:
        _logger.removeHandler(_log_handler)
        _log_handler.close()
    _log_handler = None

def log_msg(level, msg, exc_info=False):
    """Print msg to console and write it to the rotating log file when active."""
    print(msg)
    if _logger is not None:
        getattr(_logger, level, _logger.info)(msg, exc_info=exc_info)

def reset_health_metrics():
    """Reset runtime health metrics at the start of live monitoring."""
    with status_lock:
        health_metrics.update({"started_at": time.time(), "fps": 0.0, "analysed_fps": 0.0, "lag": 0.0, "tracks": 0, "reconnects": 0, "stalls": 0, "errors": 0, "last_frame_t": 0.0})

def inc_health(key, amount=1):
    """Increment a counter in health_metrics under status_lock."""
    with status_lock:
        health_metrics[key] = health_metrics.get(key, 0) + amount

def prof_add(stage, seconds):
    """Accumulate elapsed seconds for stage when --profile is active."""
    if _prof is not None and seconds > 0.0:
        _prof[stage] += seconds

def prof_inc(key, amount=1):
    """Increment an integer counter inside _prof when --profile is active."""
    if _prof is not None:
        _prof[key] += amount

def new_profile_stats():
    """Return a zeroed dictionary of R0/R0b stage timers and call counters."""
    return {
        "decode": 0.0, "motion": 0.0, "detect": 0.0, "track": 0.0,
        "fingerprint": 0.0, "clothes": 0.0, "draw": 0.0, "JPEG": 0.0, "database": 0.0,
        "fp_vote_calls": 0, "fp_vote_s": 0.0, "fp_reverify_calls": 0, "fp_reverify_s": 0.0,
        "fp_clothes_calls": 0, "fp_clothes_s": 0.0, "fp_enrol_calls": 0, "fp_enrol_s": 0.0,
        "db_conns": 0, "db_commits": 0,
    }
upload_status = {"state": "idle", "progress": 0.0, "display_name": "", "duration": 0.0, "error": ""}

def set_active_data_dir(data_dir):
    """Point db and app folder globals at data_dir for live, upload, or temp runs."""
    global DATA_FOLDER, DB_PATH, FACES_FOLDER, FRAMES_FOLDER, CLOTHES_FOLDER
    DATA_FOLDER = data_dir
    DB_PATH = os.path.join(DATA_FOLDER, "app.db")
    FACES_FOLDER = os.path.join(DATA_FOLDER, "faces")
    FRAMES_FOLDER = os.path.join(DATA_FOLDER, "frames")
    CLOTHES_FOLDER = os.path.join(DATA_FOLDER, "clothes")
    db.set_data_dir(data_dir)

def ensure_data_folders():
    """Create faces, frames, and clothes folders if they do not exist yet."""
    os.makedirs(FACES_FOLDER, exist_ok=True)
    os.makedirs(FRAMES_FOLDER, exist_ok=True)
    os.makedirs(CLOTHES_FOLDER, exist_ok=True)

def get_clip_duration(clip_file):
    """Return the total length of clip_file in seconds (frame count divided by FPS)."""
    capture = cv2.VideoCapture(clip_file)
    if not capture.isOpened():
        print(f"Error: could not open '{clip_file}' to read its length.")
        raise SystemExit(1)
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    clip_fps = capture.get(cv2.CAP_PROP_FPS) or DEFAULT_CLIP_FPS
    capture.release()
    return max(frame_count / clip_fps, MIN_CLIP_DURATION_SECONDS)

def open_capture_with_backend(source, hw_accel=None):
    """Open video source via CAP_FFMPEG with RTSP timeouts and optional HW accel."""
    if source.startswith("rtsp://"):
        opts = [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_TIMEOUT_MS, cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_TIMEOUT_MS]
        if hw_accel is not None:
            opts += [cv2.CAP_PROP_HW_ACCELERATION, hw_accel]
        return cv2.VideoCapture(source, cv2.CAP_FFMPEG, opts)
    if hw_accel is None:
        return cv2.VideoCapture(source)
    return cv2.VideoCapture(source, cv2.CAP_FFMPEG, [cv2.CAP_PROP_HW_ACCELERATION, hw_accel])

def try_open_video(source):
    """Try opening video source with configured backend and return capture or None."""
    attempts = (cv2.VIDEO_ACCELERATION_D3D11, cv2.VIDEO_ACCELERATION_ANY, None) if USE_HW_DECODE else (None,)
    for hw_accel in attempts:
        capture = open_capture_with_backend(source, hw_accel)
        if capture.isOpened():
            return capture
        capture.release()
    return None

def open_video(source):
    """Open video source or exit with a clear message when unavailable."""
    capture = try_open_video(source)
    if capture is not None:
        return capture
    print(f"Error: could not open video source '{source}'.")
    print("Start MediaMTX and ffmpeg first." if source.startswith("rtsp://") else f"Make sure {CLIP_FILE} is present.")
    raise SystemExit(1)

def save_face_crop(frame, face, person_id):
    """Crop a face from frame, save it under data/faces/, and return its relative path."""
    frame_height, frame_width = frame.shape[:2]
    left = max(0, int(face[0]))
    top = max(0, int(face[1]))
    right = min(frame_width, left + int(face[2]))
    bottom = min(frame_height, top + int(face[3]))
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return ""
    filename = f"face_{person_id}.jpg"
    cv2.imwrite(os.path.join(FACES_FOLDER, filename), crop)
    return f"faces/{filename}"

def save_clothes_crop(frame, face, person_id):
    """Crop the torso below face, save under clothes/, and return its relative path."""
    box = faces.torso_box(frame, face, MIN_TORSO_PIXELS)
    if box is None:
        return ""
    crop = frame[box[1]:box[3], box[0]:box[2]]
    if crop.size == 0:
        return ""
    filename = f"clothes_{person_id}.jpg"
    cv2.imwrite(os.path.join(CLOTHES_FOLDER, filename), crop)
    return f"clothes/{filename}"

def save_full_frame(frame, person_id, clip_seconds):
    """Save the full frame under data/frames/ and return its relative path."""
    tenth_seconds = int(clip_seconds * 10)
    filename = f"frame_{person_id}_{tenth_seconds}.jpg"
    cv2.imwrite(os.path.join(FRAMES_FOLDER, filename), frame)
    return f"frames/{filename}"

def enroll_known_person(person_name, person_dir, detector, recognizer):
    """Read enrolment photos from one folder and store that Known person in SQLite."""
    samples = []
    for filename in sorted(os.listdir(person_dir)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue
        image = cv2.imread(os.path.join(person_dir, filename))
        if image is None:
            continue
        found_faces = faces.detect_faces(detector, image, MIN_FACE_PIXELS)
        if found_faces:
            t_fp = time.perf_counter(); fp = faces.make_fingerprint(recognizer, image, found_faces[0])
            prof_add("fp_enrol_s", time.perf_counter() - t_fp); prof_inc("fp_enrol_calls")
            samples.append((image, found_faces[0], fp))
    if not samples:
        return
    person_id = db.add_person(DB_PATH, person_name, "known", "")
    db.update_person_crop(DB_PATH, person_id, save_face_crop(samples[0][0], samples[0][1], person_id))
    for _, _, fingerprint in samples:
        db.add_fingerprint(DB_PATH, person_id, fingerprint, source="face")

def sync_known_people_to_db(known_folder, detector, recognizer):
    """Store new known/ people into SQLite once and return all known face fingerprints."""
    os.makedirs(known_folder, exist_ok=True)
    for person_name in sorted(os.listdir(known_folder)):
        person_dir = os.path.join(known_folder, person_name)
        if os.path.isdir(person_dir) and db.get_person_by_name(DB_PATH, person_name) is None:
            enroll_known_person(person_name, person_dir, detector, recognizer)
    known_people = db.load_fingerprints_by_kind(DB_PATH, "known", source="face")
    print(f"Loaded {len(known_people)} known fingerprint(s) from database.")
    return known_people

def best_person_match(fingerprint, people_with_ids):
    """Find the closest (person_id, name, score) using vectorised cosine lookup."""
    return faces.matrix_best_match(fingerprint, people_with_ids)

def best_score_for_person(fingerprint, person_id, people_with_ids):
    """Return the highest cosine score for one person_id via NumPy matrix lookup."""
    return faces.matrix_person_max(fingerprint, person_id, people_with_ids)

def best_known_match(fingerprint, known_people):
    """Return (best_id, best_name, best_score, second_best_score) across Known people."""
    return faces.matrix_top2_known(fingerprint, known_people)

def count_person_fingerprints(person_id, people_with_ids):
    """Return how many stored fingerprints currently belong to person_id."""
    return faces.matrix_person_count(person_id, people_with_ids)

def maybe_add_unknown_fingerprint(person_id, person_name, fingerprint, score, unknown_people):
    """Save a new-look face fingerprint (below NEW_LOOK_BELOW) for an Unknown up to the limit."""
    if score < NEW_LOOK_BELOW and count_person_fingerprints(person_id, unknown_people) < MAX_UNKNOWN_FINGERPRINTS:
        t0 = time.perf_counter()
        db.add_fingerprint(DB_PATH, person_id, fingerprint, source="face")
        prof_add("database", time.perf_counter() - t0); prof_inc("db_conns"); prof_inc("db_commits")
        unknown_people.append((person_id, person_name, fingerprint))

def maybe_add_clothes_fingerprint(person_id, person_name, clothes_vector, unknown_clothes):
    """Save a clothes fingerprint for an Unknown person up to MAX_CLOTHES_FINGERPRINTS."""
    if clothes_vector is None:
        return
    if count_person_fingerprints(person_id, unknown_clothes) < MAX_CLOTHES_FINGERPRINTS:
        t0 = time.perf_counter()
        db.add_fingerprint(DB_PATH, person_id, clothes_vector, source="clothes")
        prof_add("database", time.perf_counter() - t0); prof_inc("db_conns"); prof_inc("db_commits")
        unknown_clothes.append((person_id, person_name, clothes_vector))

def match_unknown_by_clothes(averaged_face, averaged_clothes, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds):
    """Join a recently seen Unknown using weak face similarity plus strong clothes match."""
    if averaged_clothes is None:
        return None, None, 0.0
    seen_ids = {pid: name for pid, name, _ in unknown_clothes}
    best_id, best_name, best_clothes_score = None, None, 0.0
    for person_id, person_name in seen_ids.items():
        last_time = unknown_last_seen.get(person_id)
        if last_time is None or abs(clip_seconds - last_time) > CLOTHES_MEMORY_SECONDS:
            continue
        if best_score_for_person(averaged_face, person_id, unknown_people) < UNKNOWN_WEAK_THRESHOLD:
            continue
        clothes_score = best_score_for_person(averaged_clothes, person_id, unknown_clothes)
        if clothes_score >= CLOTHES_THRESHOLD and clothes_score > best_clothes_score:
            best_id, best_name, best_clothes_score = person_id, person_name, clothes_score
    return best_id, best_name, best_clothes_score

def record_new_unknown(frame, face, fingerprint, clothes_vector, unknown_people, unknown_clothes):
    """Save a never-before-seen Unknown person to SQLite and return (id, name)."""
    t0 = time.perf_counter()
    person_name = f"Unknown {db.next_unknown_number(DB_PATH)}"
    person_id = db.add_person(DB_PATH, person_name, "unknown", "")
    prof_add("database", time.perf_counter() - t0); prof_inc("db_conns", 2); prof_inc("db_commits", 1)
    face_crop, clothes_crop = save_face_crop(frame, face, person_id), save_clothes_crop(frame, face, person_id)
    t1 = time.perf_counter()
    db.update_person_crop(DB_PATH, person_id, face_crop)
    db.update_person_clothes_crop(DB_PATH, person_id, clothes_crop)
    db.add_fingerprint(DB_PATH, person_id, fingerprint, source="face")
    prof_add("database", time.perf_counter() - t1); prof_inc("db_conns", 3); prof_inc("db_commits", 3)
    unknown_people.append((person_id, person_name, fingerprint))
    maybe_add_clothes_fingerprint(person_id, person_name, clothes_vector, unknown_clothes)
    print(f"New person saved: {person_name}")
    return person_id, person_name

def maybe_save_appearance(frame, person_id, person_name, clip_seconds, last_seen_seconds):
    """Record a new appearance if this person has been away longer than the gap."""
    previous_seconds = last_seen_seconds.get(person_id)
    if previous_seconds is None or abs(clip_seconds - previous_seconds) > NEW_APPEARANCE_GAP_SECONDS:
        frame_path = save_full_frame(frame, person_id, clip_seconds)
        t0 = time.perf_counter()
        db.add_appearance(DB_PATH, person_id, clip_seconds, frame_path)
        prof_add("database", time.perf_counter() - t0); prof_inc("db_conns"); prof_inc("db_commits")
        print(f"Saved appearance: {person_name} at {clip_seconds:.1f}s")
    last_seen_seconds[person_id] = clip_seconds

def draw_cached_tracks(frame, tracks, scale=1.0):
    """Draw active track boxes and labels on frame scaled by scale."""
    for track in tracks:
        if track["hits"] < TRACK_MIN_HITS:
            continue
        box = track["box"] if scale == 1.0 else [v * scale for v in track["box"]]
        if track["person_id"] is None:
            draw_face_label(frame, box, "Analysing", GREY_COLOR)
        elif track["is_known"]:
            draw_face_label(frame, box, f"{track['person_name']} ({track['score']:.2f})", KNOWN_COLOR)
        else:
            draw_face_label(frame, box, track["person_name"], UNKNOWN_COLOR)

def draw_fps(frame, frames_per_second):
    """Draw the current frames-per-second number in the top-left corner."""
    label = f"FPS: {frames_per_second:.1f}"
    cv2.putText(frame, label, FPS_TEXT_POSITION, cv2.FONT_HERSHEY_SIMPLEX, FPS_FONT_SCALE, FPS_TEXT_COLOR, BOX_THICKNESS)

def draw_face_label(frame, face, label_text, box_color):
    """Draw a colored box and name or Unknown label above a detected face."""
    left, top, width, height = int(face[0]), int(face[1]), int(face[2]), int(face[3])
    cv2.rectangle(frame, (left, top), (left + width, top + height), box_color, BOX_THICKNESS)
    text_y = max(top - LABEL_Y_OFFSET, MIN_LABEL_Y)
    cv2.putText(frame, label_text, (left, text_y), cv2.FONT_HERSHEY_SIMPLEX, LABEL_FONT_SCALE, box_color, BOX_THICKNESS)

def draw_torso_debug_box(frame, face):
    """Draw the estimated torso box in blue when DRAW_TORSO_BOX is enabled."""
    box = faces.torso_box(frame, face, MIN_TORSO_PIXELS)
    if box is not None:
        cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), TORSO_COLOR, BOX_THICKNESS)

def box_iou(box_a, box_b):
    """Return intersection-over-union between two [x, y, width, height] boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    inter_w = max(0.0, min(ax1 + aw, bx1 + bw) - max(ax1, bx1))
    inter_h = max(0.0, min(ay1 + ah, by1 + bh) - max(ay1, by1))
    inter_area = inter_w * inter_h
    union_area = aw * ah + bw * bh - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0

def new_track(face_box):
    """Create a fresh face track dictionary with no decided identity yet."""
    return {
        "box": face_box, "last_box": face_box, "velocity": (0.0, 0.0),
        "missed_frames": 0, "hits": 1, "wait_frames": 0, "decided_frames": 0, "reverify_fails": 0,
        "known_votes": [], "strict_votes": [], "clothes_fingerprints": [],
        "person_id": None, "person_name": None, "is_known": False, "score": 0.0,
    }

def track_pair_score(face_box, track_box):
    """Return (iou, -dist) if pair passes IoU or centre-distance + size-ratio gate, else None."""
    iou = box_iou(face_box, track_box)
    fcx, fcy = face_box[0] + face_box[2] / 2.0, face_box[1] + face_box[3] / 2.0
    tcx, tcy = track_box[0] + track_box[2] / 2.0, track_box[1] + track_box[3] / 2.0
    dist = math.hypot(fcx - tcx, fcy - tcy)
    if iou >= TRACK_IOU_MIN:
        return (iou, -dist)
    max_side = max(face_box[2], face_box[3], track_box[2], track_box[3], 1.0)
    ratio = max(face_box[2], face_box[3]) / max(track_box[2], track_box[3], 1.0)
    if dist <= TRACK_CENTRE_DISTANCE * max_side and TRACK_SIZE_RATIO_MIN <= ratio <= TRACK_SIZE_RATIO_MAX:
        return (iou, -dist)
    return None

def update_matched_track(track, face_box):
    """Update matched track box, velocity from last two matches, and hit count."""
    steps = track["missed_frames"] + 1
    lcx, lcy = track["last_box"][0] + track["last_box"][2] / 2.0, track["last_box"][1] + track["last_box"][3] / 2.0
    ncx, ncy = face_box[0] + face_box[2] / 2.0, face_box[1] + face_box[3] / 2.0
    track["velocity"] = ((ncx - lcx) / steps, (ncy - lcy) / steps)
    track["last_box"], track["box"], track["missed_frames"] = face_box, face_box, 0
    track["hits"] += 1

def ranked_track_pairs(boxes, tracks):
    """Return valid (iou, -dist, track_index, face_index) pairs sorted highest first."""
    cands = []
    for ti, track in enumerate(tracks):
        for fi, fbox in enumerate(boxes):
            sc = track_pair_score(fbox, track["box"])
            if sc is not None:
                cands.append((sc[0], sc[1], ti, fi))
    return sorted(cands, reverse=True)

def match_faces_to_tracks(detected_faces, tracks):
    """Greedily match (track, face) pairs by highest IoU, returning (face_tracks, matched_indices)."""
    boxes = [[float(f[0]), float(f[1]), float(f[2]), float(f[3])] for f in detected_faces]
    matched_t, face_tracks = set(), [None] * len(boxes)
    for _, _, ti, fi in ranked_track_pairs(boxes, tracks):
        if ti not in matched_t and face_tracks[fi] is None:
            matched_t.add(ti)
            update_matched_track(tracks[ti], boxes[fi])
            face_tracks[fi] = tracks[ti]
    for fi, fbox in enumerate(boxes):
        if face_tracks[fi] is None:
            tracks.append(new_track(fbox))
            matched_t.add(len(tracks) - 1)
            face_tracks[fi] = tracks[-1]
    return face_tracks, matched_t

def find_overlapping_tracks(tracks, matched_indices):
    """Return set of track ids for matched tracks overlapping another by OVERLAP_SKIP_IOU."""
    active = [tracks[i] for i in matched_indices]
    overlapping = set()
    for i in range(len(active)):
        for j in range(i + 1, len(active)):
            if box_iou(active[i]["box"], active[j]["box"]) >= OVERLAP_SKIP_IOU:
                overlapping.add(id(active[i]))
                overlapping.add(id(active[j]))
    return overlapping

def max_missed_for(every_n):
    """Return allowed missed analysed frames so absence time stays constant across N."""
    return max(1, round(TRACK_MAX_MISSED_FRAMES / every_n))

def prune_missed_tracks(tracks, matched_indices, max_missed):
    """Advance unmatched tracks, drop stale ones, and cap at MAX_ACTIVE_TRACKS."""
    kept_tracks = []
    for index, track in enumerate(tracks):
        if index not in matched_indices:
            track["missed_frames"] += 1
            vx, vy = track["velocity"]
            track["box"] = [track["box"][0] + vx, track["box"][1] + vy, track["box"][2], track["box"][3]]
        if track["missed_frames"] <= max_missed:
            kept_tracks.append(track)
    if len(kept_tracks) > MAX_ACTIVE_TRACKS:
        kept_tracks = sorted(kept_tracks, key=lambda t: t["hits"], reverse=True)[:MAX_ACTIVE_TRACKS]
    tracks[:] = kept_tracks

def join_existing_unknown(averaged_face, averaged_clothes, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes):
    """Try joining an existing Unknown by face score or recent clothes match."""
    person_id, person_name, score = best_person_match(averaged_face, unknown_people)
    if person_id is not None and score >= UNKNOWN_MATCH_THRESHOLD:
        maybe_add_unknown_fingerprint(person_id, person_name, averaged_face, score, unknown_people)
        if use_clothes:
            maybe_add_clothes_fingerprint(person_id, person_name, averaged_clothes, unknown_clothes)
        return person_id, person_name, score
    if use_clothes:
        t0 = time.perf_counter()
        clothes_id, clothes_name, _ = match_unknown_by_clothes(averaged_face, averaged_clothes, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds)
        prof_add("clothes", time.perf_counter() - t0)
        if clothes_id is not None:
            face_score = best_score_for_person(averaged_face, clothes_id, unknown_people)
            maybe_add_unknown_fingerprint(clothes_id, clothes_name, averaged_face, face_score, unknown_people)
            maybe_add_clothes_fingerprint(clothes_id, clothes_name, averaged_clothes, unknown_clothes)
            return clothes_id, clothes_name, face_score
    return None, None, score

def vote_agrees(fingerprint, votes):
    """Return True if votes is empty or fingerprint agrees with their average."""
    if not votes:
        return True
    return faces.cosine_score(fingerprint, faces.average_fingerprints(votes)) >= VOTE_AGREE_MIN

def collect_track_votes(frame, face, track, recognizer, is_strict, use_clothes):
    """Append agreeing usable fingerprint to known_votes and strict-only to strict_votes."""
    t_fp = time.perf_counter()
    fingerprint = faces.make_fingerprint(recognizer, frame, face)
    prof_add("fp_vote_s", time.perf_counter() - t_fp); prof_inc("fp_vote_calls")
    if vote_agrees(fingerprint, track["known_votes"]):
        track["known_votes"].append(fingerprint)
    if not is_strict:
        return
    if vote_agrees(fingerprint, track["strict_votes"]):
        track["strict_votes"].append(fingerprint)
    if use_clothes and len(track["clothes_fingerprints"]) < MAX_CLOTHES_FINGERPRINTS:
        t0 = time.perf_counter()
        clothes_vector = faces.clothes_fingerprint(frame, face, MIN_TORSO_PIXELS)
        dt = time.perf_counter() - t0
        prof_add("clothes", dt); prof_add("fp_clothes_s", dt); prof_inc("fp_clothes_calls")
        if clothes_vector is not None:
            track["clothes_fingerprints"].append(clothes_vector)

def try_fast_known(track, known_people):
    """Decide Known immediately when the latest usable vote clears the fast-path gate."""
    pid, pname, score, second_score = best_known_match(track["known_votes"][-1], known_people)
    if pid is not None and score >= FAST_KNOWN_SCORE and (score - second_score) >= FAST_KNOWN_MARGIN:
        track["person_id"], track["person_name"], track["is_known"], track["score"] = pid, pname, True, score
        return True
    return False

def try_decide_unknown(frame, face, track, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes):
    """Join an existing Unknown at 3 strict votes, or create a new Unknown at 5."""
    avg_strict = faces.average_fingerprints(track["strict_votes"])
    avg_clothes = faces.average_fingerprints(track["clothes_fingerprints"]) if use_clothes and track["clothes_fingerprints"] else None
    pid, pname, score = join_existing_unknown(avg_strict, avg_clothes, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes)
    if pid is None:
        if len(track["strict_votes"]) < CONFIRM_GOOD_FACES:
            return False
        pid, pname = record_new_unknown(frame, face, avg_strict, avg_clothes if use_clothes else None, unknown_people, unknown_clothes)
    track["person_id"], track["person_name"], track["is_known"], track["score"] = pid, pname, False, score
    return True

def try_decide_track(frame, face, track, known_people, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes):
    """Try fast Known, averaged Known (2 votes), or confirmed Unknown."""
    if track["known_votes"] and try_fast_known(track, known_people):
        return True
    if len(track["known_votes"]) >= KNOWN_VOTES_NEEDED:
        pid, pname, score, second_score = best_known_match(faces.average_fingerprints(track["known_votes"]), known_people)
        if pid is not None and score >= MATCH_THRESHOLD and (score - second_score) >= MATCH_MARGIN:
            track["person_id"], track["person_name"], track["is_known"], track["score"] = pid, pname, True, score
            return True
    if len(track["strict_votes"]) >= UNKNOWN_VOTES_NEEDED:
        return try_decide_unknown(frame, face, track, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes)
    return False

def reset_track_identity(track):
    """Clear a track's identity and votes after consecutive re-verification failures."""
    track["person_id"], track["person_name"], track["is_known"], track["score"] = None, None, False, 0.0
    track["known_votes"], track["strict_votes"], track["clothes_fingerprints"] = [], [], []
    track["decided_frames"], track["reverify_fails"] = 0, 0

def maybe_reverify_track(frame, face, track, recognizer, known_people, unknown_people):
    """Periodically re-check a decided track and reset it if it fails twice in a row."""
    track["decided_frames"] += 1
    if track["decided_frames"] % REVERIFY_EVERY != 0:
        return
    pool = known_people if track["is_known"] else unknown_people
    t_fp = time.perf_counter()
    fp = faces.make_fingerprint(recognizer, frame, face)
    prof_add("fp_reverify_s", time.perf_counter() - t_fp); prof_inc("fp_reverify_calls")
    score = best_score_for_person(fp, track["person_id"], pool)
    if score < REVERIFY_MIN:
        track["reverify_fails"] += 1
        if track["reverify_fails"] >= REVERIFY_FAILS_NEEDED:
            reset_track_identity(track)
    else:
        track["reverify_fails"] = 0

def process_tracked_face(frame, face, track, recognizer, known_people, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes, skip_fp=False):
    """Collect agreeing votes until decided, then re-verify periodically."""
    is_strict = faces.is_good_face(face, GOOD_DETECT_SCORE, GOOD_FACE_PIXELS, GOOD_NOSE_OFFSET_RATIO)
    is_usable = is_strict or faces.is_usable_face(face, RELAXED_DETECT_SCORE, RELAXED_FACE_PIXELS, RELAXED_NOSE_OFFSET_RATIO)
    if not is_usable:
        return None, "...", GREY_COLOR
    if track["person_id"] is None:
        if skip_fp:
            return None, "Analysing", GREY_COLOR
        collect_track_votes(frame, face, track, recognizer, is_strict, use_clothes)
        if not try_decide_track(frame, face, track, known_people, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes):
            return None, "Analysing", GREY_COLOR
    elif not skip_fp:
        maybe_reverify_track(frame, face, track, recognizer, known_people, unknown_people)
        if track["person_id"] is None:
            return None, "Analysing", GREY_COLOR
    if not track["is_known"]:
        unknown_last_seen[track["person_id"]] = clip_seconds
    return (track["person_id"], f"{track['person_name']} ({track['score']:.2f})", KNOWN_COLOR) if track["is_known"] else (track["person_id"], track["person_name"], UNKNOWN_COLOR)

def record_seen_together(tracks, matched_indices):
    """Record every pair of distinct decided person IDs active in the same frame."""
    active_ids = sorted({tracks[i]["person_id"] for i in matched_indices if tracks[i]["person_id"] is not None})
    t0 = time.perf_counter()
    for idx_a in range(len(active_ids)):
        for idx_b in range(idx_a + 1, len(active_ids)):
            db.add_seen_together(DB_PATH, active_ids[idx_a], active_ids[idx_b])
            prof_inc("db_conns"); prof_inc("db_commits")
    prof_add("database", time.perf_counter() - t0)

def average_unknown_vectors(unknown_people):
    """Return sorted list of (person_id, person_name, avg_vector) for Unknowns."""
    grouped, names = {}, {}
    for pid, pname, vec in unknown_people:
        names[pid] = pname
        grouped.setdefault(pid, []).append(vec)
    return [(pid, names[pid], faces.average_fingerprints(grouped[pid])) for pid in sorted(grouped)]

def apply_merge_in_memory(keep_id, keep_name, drop_id, unknown_people, unknown_clothes, tracks):
    """Reassign in-memory fingerprints and active tracks from drop_id to keep_id."""
    unknown_people[:] = [(keep_id if p == drop_id else p, keep_name if p == drop_id else n, v) for p, n, v in unknown_people]
    unknown_clothes[:] = [(keep_id if p == drop_id else p, keep_name if p == drop_id else n, v) for p, n, v in unknown_clothes]
    faces.invalidate_index(unknown_people); faces.invalidate_index(unknown_clothes)
    for track in tracks:
        if track["person_id"] == drop_id:
            track["person_id"], track["person_name"] = keep_id, keep_name

def merge_if_match(keep_item, drop_item, seen_pairs, unknown_people, unknown_clothes, tracks, score):
    """Merge drop_item into keep_item when never seen together in SQLite."""
    keep_id, keep_name, _ = keep_item
    drop_id, drop_name, _ = drop_item
    if (keep_id, drop_id) in seen_pairs:
        return False
    t0 = time.perf_counter()
    db.merge_people(DB_PATH, keep_id, drop_id)
    prof_add("database", time.perf_counter() - t0); prof_inc("db_conns"); prof_inc("db_commits")
    apply_merge_in_memory(keep_id, keep_name, drop_id, unknown_people, unknown_clothes, tracks)
    print(f"Merged {drop_name} into {keep_name} (score={score:.2f})")
    return True

def maybe_merge_unknowns(unknown_people, unknown_clothes, tracks, recent_only=True):
    """Merge matching Unknown cards via matrix lookup and prune bounded seen_together."""
    t0 = time.perf_counter()
    seen_pairs = db.list_seen_together(DB_PATH)
    prof_add("database", time.perf_counter() - t0); prof_inc("db_conns")
    if len(seen_pairs) > MAX_SEEN_TOGETHER_ROWS:
        db.prune_seen_together(DB_PATH, MAX_SEEN_TOGETHER_ROWS)
    avgs = average_unknown_vectors(unknown_people)
    candidates = faces.candidate_merge_pairs(avgs, MERGE_RECENT_UNKNOWNS if recent_only else 0, MERGE_THRESHOLD)
    dropped, merges = set(), []
    for ki, di, sc in candidates:
        k_item, d_item = avgs[ki], avgs[di]
        if k_item[0] not in dropped and d_item[0] not in dropped and merge_if_match(k_item, d_item, seen_pairs, unknown_people, unknown_clothes, tracks, sc):
            dropped.add(d_item[0]); merges.append((k_item[1], d_item[1], sc))
    return merges

def select_fp_tracks(detected_faces, face_tracks, overlapping):
    """Pick up to MAX_FINGERPRINTS_PER_FRAME tracks needing fingerprints, longest-waiting first."""
    needing = []
    for face, track in zip(detected_faces, face_tracks):
        if track["hits"] < TRACK_MIN_HITS or id(track) in overlapping:
            continue
        if not faces.is_usable_face(face, RELAXED_DETECT_SCORE, RELAXED_FACE_PIXELS, RELAXED_NOSE_OFFSET_RATIO):
            continue
        if track["person_id"] is None or (track["decided_frames"] + 1) % REVERIFY_EVERY == 0:
            needing.append(track)
    needing.sort(key=lambda t: t["wait_frames"], reverse=True)
    allowed = {id(t) for t in needing[:MAX_FINGERPRINTS_PER_FRAME]}
    for track in needing:
        track["wait_frames"] = 0 if id(track) in allowed else track["wait_frames"] + 1
    return allowed

def prof_sub_total():
    """Return combined clothes and database seconds so fingerprint avoids double-counting."""
    return (_prof["clothes"] + _prof["database"]) if _prof is not None else 0.0

def track_assign_step(detected_faces, tracks):
    """Associate detections with tracks, find overlaps, and apply the SFace frame budget."""
    t_tr = time.perf_counter()
    face_tracks, matched_indices = match_faces_to_tracks(detected_faces, tracks)
    overlapping = find_overlapping_tracks(tracks, matched_indices)
    fp_allowed = select_fp_tracks(detected_faces, face_tracks, overlapping)
    prof_add("track", time.perf_counter() - t_tr)
    return face_tracks, matched_indices, overlapping, fp_allowed

def step_one_face(frame, face, track, clip_seconds, recognizer, state, fp_allowed, draw, save_appearances, hooks):
    """Process one matched (face, track) pair through the shared recognition logic."""
    pre = hooks["on_pre_face"](hooks["ctx"], face, track, fp_allowed) if hooks and "on_pre_face" in hooks else None
    if track["hits"] < TRACK_MIN_HITS:
        if hooks and "on_new_track" in hooks:
            hooks["on_new_track"](hooks["ctx"], face, track, pre)
        return None
    if draw and DRAW_TORSO_BOX:
        draw_torso_debug_box(frame, face)
    sub_before, t1 = prof_sub_total(), time.perf_counter()
    decided_id, label_text, box_color = process_tracked_face(frame, face, track, recognizer, state["known"], state["unknown"], state["clothes"], state["last_seen"], clip_seconds, USE_CLOTHES, id(track) not in fp_allowed)
    fp_dt = time.perf_counter() - t1
    prof_add("fingerprint", fp_dt - (prof_sub_total() - sub_before))
    if save_appearances and decided_id is not None:
        maybe_save_appearance(frame, decided_id, track["person_name"], clip_seconds, state["appear_seen"])
    if draw:
        draw_face_label(frame, face, label_text, box_color)
    if hooks and "on_face" in hooks:
        hooks["on_face"](hooks["ctx"], frame, face, track, decided_id, fp_dt, pre)
    return decided_id

def make_motion_thumb(frame, thumb_width):
    """Shrink frame to a small greyscale thumbnail for cheap motion checks."""
    h, w = frame.shape[:2]
    thumb_h = max(1, int(round(h * (thumb_width / float(w)))))
    small = cv2.resize(frame, (thumb_width, thumb_h), interpolation=cv2.INTER_AREA) if w > thumb_width else frame
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

def should_run_detection(frame, clip_seconds, state):
    """Return True when active tracks, recent motion, or 1s idle refresh requires YuNet."""
    t0 = time.perf_counter()
    m = state.setdefault("motion", {"prev": None, "hold_until": -1.0, "last_det": -1.0, "last_t": 0.0})
    if clip_seconds < m["last_t"]:
        m["hold_until"], m["last_det"] = -1.0, -1.0
    m["last_t"] = clip_seconds
    thumb = make_motion_thumb(frame, MOTION_THUMB_WIDTH)
    prev, m["prev"] = m["prev"], thumb
    frac = float(np.mean(cv2.absdiff(thumb, prev) >= MOTION_PIXEL_DELTA)) if prev is not None else 0.0
    if prev is not None and MOTION_MIN_FRACTION <= frac < GLOBAL_CHANGE_FRACTION:
        m["hold_until"] = clip_seconds + MOTION_HOLD_SECONDS
    due = (prev is None) or bool(state["tracks"]) or (clip_seconds <= m["hold_until"]) or (clip_seconds - m["last_det"] >= IDLE_DETECT_EVERY_SECONDS)
    if due:
        m["last_det"] = clip_seconds
    prof_add("motion", time.perf_counter() - t0)
    return due

def detect_if_needed(frame, clip_seconds, detector, state):
    """Run YuNet when motion gate allows, returning (detected_faces, detect_dt)."""
    if not should_run_detection(frame, clip_seconds, state):
        return [], 0.0
    t0 = time.perf_counter()
    found = faces.detect_faces(detector, frame, MIN_FACE_PIXELS, DETECT_MAX_WIDTH, LANDMARK_REFINE_PAD, LANDMARK_REFINE_MIN_SCALE)
    detect_dt = time.perf_counter() - t0; prof_add("detect", detect_dt)
    return found, detect_dt

def step_frame_pipeline(frame, clip_seconds, detector, recognizer, state, draw=False, save_appearances=True, hooks=None):
    """Run one shared detect-track-match-prune pipeline step for live, upload, and measure."""
    detected_faces, detect_dt = detect_if_needed(frame, clip_seconds, detector, state)
    face_tracks, matched_indices, overlapping, fp_allowed = track_assign_step(detected_faces, state["tracks"])
    if hooks and "on_detect" in hooks:
        hooks["on_detect"](hooks["ctx"], detected_faces, detect_dt, overlapping)
    decided_ids = [step_one_face(frame, f, t, clip_seconds, recognizer, state, fp_allowed, draw, save_appearances, hooks) for f, t in zip(detected_faces, face_tracks)]
    if hooks and "on_post_faces" in hooks:
        hooks["on_post_faces"](hooks["ctx"], detected_faces, face_tracks, decided_ids)
    record_seen_together(state["tracks"], matched_indices)
    if hooks and "on_before_prune" in hooks:
        hooks["on_before_prune"](hooks["ctx"], matched_indices)
    t_pr = time.perf_counter()
    prune_missed_tracks(state["tracks"], matched_indices, max_missed_for(state.get("every_n", ANALYSE_EVERY_N_FRAMES)))
    prof_add("track", time.perf_counter() - t_pr)
    return detected_faces, face_tracks, matched_indices

def handle_frame(frame, detector, recognizer, known_people, unknown_people, unknown_clothes, unknown_last_seen, last_seen_seconds, tracks, clip_seconds, motion_state=None, draw=True):
    """Detect faces, track them across frames, and record appearances once decided."""
    state = {"known": known_people, "unknown": unknown_people, "clothes": unknown_clothes, "last_seen": unknown_last_seen, "appear_seen": last_seen_seconds, "tracks": tracks, "every_n": ANALYSE_EVERY_N_FRAMES}
    if motion_state:
        state["motion"] = motion_state
    step_frame_pipeline(frame, clip_seconds, detector, recognizer, state, draw=draw, save_appearances=True)

def load_xml_groundtruth(xml_path):
    """Parse ChokePoint XML into {frame_number: [(person_id, lx, ly, rx, ry), ...]}."""
    if not os.path.isfile(xml_path):
        return None
    root = ET.parse(xml_path).getroot()
    frames = {}
    for frame_el in root.findall("frame"):
        people = []
        for person_el in frame_el.findall("person"):
            le, re = person_el.find("leftEye"), person_el.find("rightEye")
            if le is not None and re is not None:
                people.append((person_el.get("id"), float(le.get("x")), float(le.get("y")), float(re.get("x")), float(re.get("y"))))
        frames[frame_el.get("number")] = people
    return frames

def eyes_inside_box(box, gt_person):
    """Return True when both labelled eyes of gt_person lie inside [x, y, w, h]."""
    x, y, w, h = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    _, lx, ly, rx, ry = gt_person
    return (x <= lx <= x + w and y <= ly <= y + h) and (x <= rx <= x + w and y <= ry <= y + h)

def match_box_to_gt(box, gt_people):
    """Return ('match', person_id), ('ambiguous', None), or ('false', None)."""
    hits = [gt[0] for gt in gt_people if eyes_inside_box(box, gt)]
    if len(hits) == 1:
        return "match", hits[0]
    if len(hits) > 1:
        return "ambiguous", None
    return "false", None

def init_measure_stats(has_gt):
    """Create an empty dictionary of counters for S14a measurement."""
    return {
        "has_gt": has_gt,
        "frames": 0,
        "video_frames": 0,
        "detect_s": 0.0, "fp_s": 0.0,
        "detections": 0,
        "good_faces": 0,
        "usable_faces": 0,
        "false_boxes": 0,
        "ambiguous_boxes": 0,
        "recall": {"<20": [0, 0], "20-30": [0, 0], ">=30": [0, 0]},
        "outcomes": [],
        "decided": [],
        "cards": set(),
        "finished_tracks": [],
        "visits": [], "all_gt_single": [], "undecided_gt": [], "pass_cards": [], "merges": [],
        "decided_stranger_tracks": 0, "decided_stranger_reasons": [0] * 8,
    }

def update_track_meta(face, track, track_meta):
    """Track best width, detector score, and nose offset ratio for a track."""
    w, sc = float(face[2]), float(face[14])
    eye_d = abs(float(face[6]) - float(face[4]))
    nose = abs(float(face[8]) - (float(face[4]) + float(face[6])) / 2.0) / eye_d if eye_d > 0 else 1.0
    m = track_meta.setdefault(id(track), [0.0, 0.0, 1.0])
    if sc > m[1]:
        m[0], m[1], m[2] = max(m[0], w), sc, nose
    elif w > m[0]:
        m[0] = w

def classify_strict_reason(face, track, was_decided, is_new, overlapping, fp_allowed, prev_strict):
    """Return index 0..7 for why a face did or did not add a strict fingerprint."""
    if is_new or was_decided:
        return 6
    if id(track) in overlapping:
        return 3
    if float(face[14]) < GOOD_DETECT_SCORE:
        return 0
    if float(face[2]) < GOOD_FACE_PIXELS or float(face[3]) < GOOD_FACE_PIXELS:
        return 1
    eye_d = abs(float(face[6]) - float(face[4]))
    nose = abs(float(face[8]) - (float(face[4]) + float(face[6])) / 2.0) / eye_d if eye_d > 0 else 1.0
    if nose > GOOD_NOSE_OFFSET_RATIO:
        return 2
    if id(track) not in fp_allowed:
        return 4
    return 7 if len(track["strict_votes"]) > prev_strict else 5

def finalize_pruned_tracks(tracks, matched_indices, state, stats, max_missed):
    """Record track purity, decided status, and undecided GT details before dropping."""
    for index, track in enumerate(tracks):
        if index not in matched_indices and track["missed_frames"] + 1 > max_missed:
            record_finished_track(track, state, stats)

def record_finished_track(track, state, stats):
    """Store one finished track in finished_tracks, undecided_gt, and reason counts."""
    reals = state["active_reals"].pop(id(track), set())
    meta = state["track_meta"].pop(id(track), [0.0, 0.0, 1.0])
    reasons = state["track_reasons"].pop(id(track), [0] * 8)
    if track["hits"] < (1 if state["baseline"] else TRACK_MIN_HITS):
        return
    decided = track["person_id"] is not None
    stats["finished_tracks"].append((reals, decided))
    if not decided and reals:
        stats["undecided_gt"].append((sorted(reals), track["hits"], len(track["strict_votes"]), meta[0], meta[1], meta[2], reasons))
    elif decided and not track["is_known"] and reals:
        stats["decided_stranger_tracks"] += 1
        stats["decided_stranger_reasons"] = [a + b for a, b in zip(stats["decided_stranger_reasons"], reasons)]

def update_recall_buckets(gt_people, detected_faces, recall):
    """Update eye-distance recall buckets for every ground-truth person in one frame."""
    for gt in gt_people:
        eye_dist = math.hypot(gt[3] - gt[1], gt[4] - gt[2])
        bucket = "<20" if eye_dist < EYE_DIST_SMALL else ("20-30" if eye_dist < EYE_DIST_LARGE else ">=30")
        recall[bucket][1] += 1
        if any(eyes_inside_box(face, gt) for face in detected_faces):
            recall[bucket][0] += 1

def try_decide_unknown_baseline(frame, face, track, avg, state, clip_seconds):
    """Join or create Unknown at 3 strict votes for --baseline."""
    pid, pname, score = join_existing_unknown(avg, None, state["unknown"], state["clothes"], state["last_seen"], clip_seconds, False)
    if pid is None:
        pid, pname = record_new_unknown(frame, face, avg, None, state["unknown"], state["clothes"])
    track["person_id"], track["person_name"], track["is_known"], track["score"] = pid, pname, False, score

def process_baseline_face(frame, face, track, recognizer, state, clip_seconds):
    """Run Step 0 strict-only 3-vote logic when --baseline is active."""
    if not faces.is_good_face(face, GOOD_DETECT_SCORE, GOOD_FACE_PIXELS, GOOD_NOSE_OFFSET_RATIO):
        return None
    if track["person_id"] is None:
        track["strict_votes"].append(faces.make_fingerprint(recognizer, frame, face))
        if len(track["strict_votes"]) < UNKNOWN_VOTES_NEEDED:
            return None
        avg = faces.average_fingerprints(track["strict_votes"])
        pid, pname, score, sec = best_known_match(avg, state["known"])
        if pid is not None and score >= MATCH_THRESHOLD and (score - sec) >= MATCH_MARGIN:
            track["person_id"], track["person_name"], track["is_known"], track["score"] = pid, pname, True, score
        else:
            try_decide_unknown_baseline(frame, face, track, avg, state, clip_seconds)
    if not track["is_known"]:
        state["last_seen"][track["person_id"]] = clip_seconds
    return track["person_id"]

def measure_on_detect(ctx, detected_faces, detect_dt, overlapping):
    """Record frame detection counts, visits, recall buckets, and overlap state."""
    gt_people, frame_index, state, stats = ctx
    stats["detect_s"] += detect_dt
    stats["frames"] += 1
    stats["detections"] += len(detected_faces)
    state["overlapping"] = overlapping
    if gt_people is not None:
        update_visits_for_frame(gt_people, frame_index / MEASURE_FPS, state["active_visits"], stats["visits"])
        update_recall_buckets(gt_people, detected_faces, stats["recall"])

def measure_on_pre_face(ctx, face, track, fp_allowed):
    """Record quality gate counters and pre-decision track state before matching."""
    _, _, state, stats = ctx
    if faces.is_good_face(face, GOOD_DETECT_SCORE, GOOD_FACE_PIXELS, GOOD_NOSE_OFFSET_RATIO):
        stats["good_faces"] += 1
    if faces.is_usable_face(face, RELAXED_DETECT_SCORE, RELAXED_FACE_PIXELS, RELAXED_NOSE_OFFSET_RATIO):
        stats["usable_faces"] += 1
    update_track_meta(face, track, state["track_meta"])
    return (track["person_id"] is not None, len(track["strict_votes"]), fp_allowed)

def measure_on_face(ctx, frame, face, track, decided_id, fp_dt, pre):
    """Record S14a/c/d recognition outcomes and strict-reason counts for one tracked face."""
    gt_people, frame_index, state, stats = ctx
    was_dec, prev_s, fp_allowed = pre
    stats["fp_s"] += fp_dt
    if decided_id is not None:
        stats["cards"].add(track["person_name"])
    record_detection_gt(face, gt_people, track, decided_id, frame_index / MEASURE_FPS, state, stats)
    idx = classify_strict_reason(face, track, was_dec, False, state["overlapping"], fp_allowed, prev_s)
    state["track_reasons"].setdefault(id(track), [0] * 8)[idx] += 1

def measure_on_new_track(ctx, face, track, pre):
    """Record strict-reason count for a track below TRACK_MIN_HITS."""
    _, _, state, _ = ctx
    was_dec, prev_s, fp_allowed = pre
    idx = classify_strict_reason(face, track, was_dec, True, state["overlapping"], fp_allowed, prev_s)
    state["track_reasons"].setdefault(id(track), [0] * 8)[idx] += 1

def measure_on_post_faces(ctx, detected_faces, face_tracks, decided_ids):
    """Record S14c single-person GT outcome across all detected faces in the frame."""
    record_all_gt_single(ctx[0], detected_faces, face_tracks, decided_ids, ctx[3])

def measure_on_before_prune(ctx, matched_indices):
    """Record track stats right before missed tracks are pruned."""
    _, _, state, stats = ctx
    finalize_pruned_tracks(state["tracks"], matched_indices, state, stats, max_missed_for(state["every_n"]))

def evaluate_baseline_frame(frame, gt_people, frame_index, detector, recognizer, state, stats):
    """Run legacy Step 0 strict-only 3-vote evaluation when --baseline is active."""
    t0 = time.perf_counter()
    detected_faces = faces.detect_faces(detector, frame, MIN_FACE_PIXELS, DETECT_MAX_WIDTH, LANDMARK_REFINE_PAD, LANDMARK_REFINE_MIN_SCALE)
    stats["detect_s"] += time.perf_counter() - t0
    stats["frames"] += 1; stats["detections"] += len(detected_faces)
    if gt_people is not None:
        update_visits_for_frame(gt_people, frame_index / MEASURE_FPS, state["active_visits"], stats["visits"])
        update_recall_buckets(gt_people, detected_faces, stats["recall"])
    face_tracks, matched_indices = match_faces_to_tracks(detected_faces, state["tracks"])
    state["overlapping"] = set()
    dec_ids = [process_baseline_measure_face(frame, f, t, gt_people, frame_index, recognizer, state, stats) for f, t in zip(detected_faces, face_tracks)]
    record_all_gt_single(gt_people, detected_faces, face_tracks, dec_ids, stats)
    max_missed = max_missed_for(state["every_n"])
    finalize_pruned_tracks(state["tracks"], matched_indices, state, stats, max_missed)
    prune_missed_tracks(state["tracks"], matched_indices, max_missed)

def process_baseline_measure_face(frame, face, track, gt_people, frame_index, recognizer, state, stats):
    """Track and record S14a/c stats for one face in --baseline mode."""
    pre = measure_on_pre_face((gt_people, frame_index, state, stats), face, track, set())
    t1 = time.perf_counter()
    decided_id = process_baseline_face(frame, face, track, recognizer, state, frame_index / MEASURE_FPS)
    fp_dt = time.perf_counter() - t1
    measure_on_face((gt_people, frame_index, state, stats), frame, face, track, decided_id, fp_dt, pre)
    return decided_id

def maybe_merge_measure(clip_seconds, state, stats):
    """Run periodic Unknown cleanup during --measure and update card/decided stats."""
    if clip_seconds - state["last_merge"] < MERGE_EVERY_SECONDS:
        return
    for keep_n, drop_n, sc in maybe_merge_unknowns(state["unknown"], state["clothes"], state["tracks"]):
        stats["cards"].discard(drop_n)
        stats["decided"] = [(r, keep_n if n == drop_n else n) for r, n in stats["decided"]]
        stats["merges"].append((clip_seconds, keep_n, drop_n, sc))
    state["last_merge"] = clip_seconds

def record_all_gt_single(gt_people, detected_faces, face_tracks, decided_ids, stats):
    """Record S14c outcome over all single-person GT faces, including missed/undecided."""
    if gt_people is None or len(gt_people) != 1:
        return
    real_id = gt_people[0][0]
    for face, track, dec_id in zip(detected_faces, face_tracks, decided_ids):
        if dec_id is not None and match_box_to_gt(face, gt_people) == ("match", real_id):
            stats["all_gt_single"].append((real_id, track["person_name"], track["is_known"], True))
            return
    stats["all_gt_single"].append((real_id, None, False, False))

def evaluate_measure_frame(frame, gt_people, frame_index, detector, recognizer, state, stats):
    """Run detection, tracking, and recognition on one frame and update S14a/c stats."""
    if state["baseline"]:
        evaluate_baseline_frame(frame, gt_people, frame_index, detector, recognizer, state, stats)
        return
    hooks = {
        "ctx": (gt_people, frame_index, state, stats),
        "on_detect": measure_on_detect, "on_pre_face": measure_on_pre_face,
        "on_face": measure_on_face, "on_new_track": measure_on_new_track,
        "on_post_faces": measure_on_post_faces, "on_before_prune": measure_on_before_prune,
    }
    step_frame_pipeline(frame, frame_index / MEASURE_FPS, detector, recognizer, state, draw=False, save_appearances=False, hooks=hooks)
    maybe_merge_measure(frame_index / MEASURE_FPS, state, stats)

def update_visits_for_frame(gt_people, clip_seconds, active_visits, closed_visits):
    """Start or extend one visit per GT person, closing any after a 1-second gap."""
    for gt in gt_people:
        real_id = gt[0]
        visit = active_visits.get(real_id)
        if visit is not None and (clip_seconds - visit["last_t"]) > VISIT_GAP_SECONDS:
            closed_visits.append(visit)
            visit = None
        if visit is None:
            active_visits[real_id] = {"real_id": real_id, "start_t": clip_seconds, "last_t": clip_seconds, "decision_t": None, "pred_name": None, "is_known": False, "ever_known": False}
        else:
            visit["last_t"] = clip_seconds

def record_visit_decision(real_id, track, clip_seconds, active_visits):
    """Record the first identity decision and any Known match on an active GT visit."""
    visit = active_visits.get(real_id)
    if visit is None:
        return
    if track["is_known"]:
        visit["ever_known"] = True
    if visit["decision_t"] is None:
        visit["decision_t"] = clip_seconds
        visit["pred_name"] = track["person_name"]
        visit["is_known"] = track["is_known"]

def record_detection_gt(face, gt_people, track, decided_id, clip_seconds, state, stats):
    """Attribute one detection to its matched GT person, false box, or ambiguous."""
    if gt_people is None:
        return
    status, real_id = match_box_to_gt(face, gt_people)
    if status == "false":
        stats["false_boxes"] += 1
    elif status == "ambiguous":
        stats["ambiguous_boxes"] += 1
    else:
        state["active_reals"].setdefault(id(track), set()).add(real_id)
        stats["outcomes"].append((real_id, track["person_name"], track["is_known"], decided_id is not None))
        if decided_id is not None:
            stats["decided"].append((real_id, track["person_name"]))
            record_visit_decision(real_id, track, clip_seconds, state["active_visits"])

def measure_sequence_folder(folder, gt_map, frame_index, detector, recognizer, state, stats):
    """Evaluate every Nth image frame inside one ChokePoint sequence folder."""
    if not os.path.isdir(folder):
        print(f"Error: ChokePoint sequence folder not found at '{folder}'.")
        raise SystemExit(1)
    for filename in sorted(os.listdir(folder)):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        frame_index += 1
        stats["video_frames"] += 1
        if (frame_index - 1) % state["every_n"] != 0:
            continue
        frame = cv2.imread(os.path.join(folder, filename))
        if frame is not None:
            gt_people = gt_map.get(os.path.splitext(filename)[0], []) if gt_map is not None else None
            evaluate_measure_frame(frame, gt_people, frame_index, detector, recognizer, state, stats)
    return frame_index

def collect_measure_samples(sequence_folders, xml_dir, detector, recognizer, known_people, every_n, baseline=False):
    """Run tracked matching over all ChokePoint frames for a clip and return S14a/c stats."""
    state = {"known": known_people, "unknown": [], "clothes": [], "last_seen": {}, "tracks": [], "active_reals": {}, "track_meta": {}, "track_reasons": {}, "overlapping": set(), "active_visits": {}, "every_n": every_n, "last_merge": 0.0, "baseline": baseline}
    xml_maps = [load_xml_groundtruth(os.path.join(xml_dir, f"{os.path.basename(folder)}.xml")) for folder in sequence_folders]
    stats = init_measure_stats(all(m is not None for m in xml_maps))
    frame_index = 0
    for folder, gt_map in zip(sequence_folders, xml_maps):
        frame_index = measure_sequence_folder(folder, gt_map, frame_index, detector, recognizer, state, stats)
        stats["pass_cards"].append(len(stats["cards"]))
    for track in state["tracks"]:
        record_finished_track(track, state, stats)
    stats["visits"].extend(state["active_visits"].values())
    return stats

def summarize_recall_and_boxes(stats):
    """Print metrics (a) eye-distance recall, (b) false boxes/1k, and (c) good faces %."""
    if stats["has_gt"]:
        parts = [f"{k}: {v[0]}/{v[1]} ({100.0 * v[0] / v[1]:.1f}%)" if v[1] else f"{k}: 0/0" for k, v in stats["recall"].items()]
        print("a. Detection recall: " + " | ".join(parts))
        fp1k_an = stats["false_boxes"] * FALSE_BOXES_PER_FRAMES / max(stats["frames"], 1)
        fp1k_vid = stats["false_boxes"] * FALSE_BOXES_PER_FRAMES / max(stats["video_frames"], 1)
        print(f"b. False boxes: {fp1k_an:.1f} / 1k analysed | {fp1k_vid:.1f} / 1k video ({stats['false_boxes']} false, {stats['ambiguous_boxes']} ambiguous)")
    else:
        print("a-b. Detection recall & false boxes: N/A (no ground-truth XML for this sequence)")
    good_pct = 100.0 * stats["good_faces"] / max(stats["detections"], 1)
    usable_pct = 100.0 * stats["usable_faces"] / max(stats["detections"], 1)
    print(f"c. Gates: strict={stats['good_faces']}/{stats['detections']} ({good_pct:.1f}%) | usable={stats['usable_faces']}/{stats['detections']} ({usable_pct:.1f}%)")

def summarize_recognition_and_cards(stats, known_people):
    """Print metrics (d) recognition breakdown and (e) cards/person and wrong merges."""
    if not stats["has_gt"]:
        print(f"d-e. Recognition & merges: N/A (no ground-truth XML; {len(stats['cards'])} cards; by pass={stats['pass_cards']}; merges={len(stats['merges'])})")
        for t_s, kn, dn, sc in stats["merges"]:
            print(f"   merge at {t_s:.1f}s: {dn} -> {kn} (score={sc:.2f})")
        return
    enrolled = {name for _, name, _ in known_people}
    kf = [o for o in stats["outcomes"] if o[0] in enrolled]
    sf = [o for o in stats["outcomes"] if o[0] not in enrolled]
    ko = sum(1 for r, n, ik, dec in kf if dec and ik and n == r)
    kw, ku = sum(1 for r, n, ik, dec in kf if dec and ik and n != r), sum(1 for r, _, ik, dec in kf if dec and not ik)
    sk = sum(1 for _, _, ik, dec in sf if dec and ik)
    print(f"d. Recognition (matched faces): Known ok={ko}/{len(kf)}, wrong name={kw}/{len(kf)}, called Unknown={ku}/{len(kf)} | Strangers called Known={sk}/{len(sf)}")
    real_to_ids, id_to_reals = {}, {}
    for real_id, assigned in stats["decided"]:
        real_to_ids.setdefault(real_id, set()).add(assigned)
        id_to_reals.setdefault(assigned, set()).add(real_id)
    avg_cards = sum(len(v) for v in real_to_ids.values()) / max(len(real_to_ids), 1)
    print(f"e. Cards per real person: {avg_cards:.2f} ({len(id_to_reals)} cards / {len(real_to_ids)} people) | Wrong merges: {sum(1 for v in id_to_reals.values() if len(v) > 1)}")

def summarize_all_gt_single(all_gt_single, enrolled):
    """Print S14c recognition breakdown over all single-person GT faces."""
    kf = [row for row in all_gt_single if row[0] in enrolled]
    sf = [row for row in all_gt_single if row[0] not in enrolled]
    ok = sum(1 for r, n, ik, dec in kf if dec and ik and n == r)
    wr = sum(1 for r, n, ik, dec in kf if dec and ik and n != r)
    un = sum(1 for r, _, ik, dec in kf if dec and not ik)
    nd = sum(1 for _, _, _, dec in kf if not dec)
    sk = sum(1 for _, _, ik, dec in sf if dec and ik)
    print(f"d2. All GT single faces Known ({len(kf)}): ok={ok} ({100.0 * ok / max(len(kf), 1):.1f}%), wrong={wr}, Unknown={un}, not on decided track={nd} | Strangers Known={sk}/{len(sf)}")

def summarize_tracks(stats):
    """Print metrics (f) mixed tracks and (g) split stuck tracks."""
    total_tracks = len(stats["finished_tracks"])
    stuck = sum(1 for _, dec in stats["finished_tracks"] if not dec)
    if not stats["has_gt"]:
        print("f. Mixed tracks: N/A (no ground-truth XML)")
        print(f"g. Stuck tracks (never decided): {stuck}/{total_tracks} ({100.0 * stuck / max(total_tracks, 1):.1f}%)")
        return
    mixed = sum(1 for reals, _ in stats["finished_tracks"] if len(reals) > 1)
    s_gt = sum(1 for r, dec in stats["finished_tracks"] if not dec and r)
    n_gt = sum(1 for r, _ in stats["finished_tracks"] if r)
    s_no = sum(1 for r, dec in stats["finished_tracks"] if not dec and not r)
    print(f"f. Mixed tracks (>1 real person): {mixed}/{total_tracks}")
    print(f"g. Stuck tracks: total={stuck}/{total_tracks} ({100.0 * stuck / max(total_tracks, 1):.1f}%) | GT={s_gt}/{n_gt} ({100.0 * s_gt / max(n_gt, 1):.1f}%) | non-GT={s_no}/{max(total_tracks - n_gt, 0)}")
    for reals, hits, strict_n, bw, bsc, bnose, _ in stats["undecided_gt"]:
        print(f"   undecided GT {reals}: hits={hits}, strict={strict_n}, best_w={bw:.0f}, best_score={bsc:.2f}, nose_offset={bnose:.2f}")
    if stats["undecided_gt"]:
        summarize_fail_reasons(stats)

def summarize_fail_reasons(stats):
    """Print per-frame strict-fingerprint gate failure table for undecided GT and decided strangers."""
    hdr = "   Track                 | Total | <Score | <Px | >Nose | Ovlp | MaxFP | Vote | Dec/New | Added"
    print("   Strict-fingerprint frame breakdown:")
    print(hdr)
    for reals, _, _, _, _, _, r in stats["undecided_gt"]:
        print(f"   {str(reals):<21} | {sum(r):>5} | {r[0]:>6} | {r[1]:>3} | {r[2]:>5} | {r[3]:>4} | {r[4]:>5} | {r[5]:>4} | {r[6]:>7} | {r[7]:>5}")
    dr = stats["decided_stranger_reasons"]
    lbl = f"Decided strangers ({stats['decided_stranger_tracks']})"
    print(f"   {lbl:<21} | {sum(dr):>5} | {dr[0]:>6} | {dr[1]:>3} | {dr[2]:>5} | {dr[3]:>4} | {dr[4]:>5} | {dr[5]:>4} | {dr[6]:>7} | {dr[7]:>5}")

def summarize_speed(stats):
    """Print metric (h) faces/frame, detect/fingerprint ms, video FPS, and CPU ms/s."""
    frames = max(stats["frames"], 1)
    det_ms = stats["detect_s"] * MS_PER_SECOND / frames
    fp_ms = stats["fp_s"] * MS_PER_SECOND / frames
    total_s = stats["detect_s"] + stats["fp_s"]
    cpu_ms_per_sec = total_s * MS_PER_SECOND / max(stats["video_frames"] / MEASURE_FPS, 1e-6)
    video_fps = stats["video_frames"] / total_s if total_s > 0 else 0.0
    speedup = MS_PER_SECOND / max(cpu_ms_per_sec, 1e-6)
    print(f"h. Speed: {stats['detections'] / frames:.2f} faces/frame | detect={det_ms:.1f} ms/frame | fingerprint={fp_ms:.1f} ms/frame | {video_fps:.1f} video FPS | CPU={cpu_ms_per_sec:.0f} ms/s ({speedup:.2f}x real-time)")

def summarize_visits(stats, known_people):
    """Print visit-level Known/stranger outcomes and median time to decision."""
    if not stats["has_gt"]:
        print("v. Visits: N/A (no ground-truth XML)")
        return
    enrolled = {name for _, name, _ in known_people}
    kv = [v for v in stats["visits"] if v["real_id"] in enrolled]
    sv = [v for v in stats["visits"] if v["real_id"] not in enrolled]
    k_ok = sum(1 for v in kv if v["decision_t"] is not None and v["is_known"] and v["pred_name"] == v["real_id"])
    k_wr = sum(1 for v in kv if v["decision_t"] is not None and v["is_known"] and v["pred_name"] != v["real_id"])
    k_un = sum(1 for v in kv if v["decision_t"] is not None and not v["is_known"])
    k_nd = sum(1 for v in kv if v["decision_t"] is None)
    s_kn = sum(1 for v in sv if v["ever_known"])
    s_un = sum(1 for v in sv if v["decision_t"] is not None and not v["ever_known"])
    s_nd = sum(1 for v in sv if v["decision_t"] is None)
    delays = sorted(v["decision_t"] - v["start_t"] for v in stats["visits"] if v["decision_t"] is not None)
    med = delays[len(delays) // 2] if delays else 0.0
    print(f"v. Known visits ({len(kv)}): ok={k_ok}, wrong={k_wr}, Unknown={k_un}, undecided={k_nd} | Stranger visits ({len(sv)}): called Known={s_kn}, Unknown={s_un}, undecided={s_nd} | median decision={med:.2f}s")

def check_known_people_db(db_path):
    """Verify the main database holds exactly 15 Known people with no duplicate names."""
    if not os.path.exists(db_path):
        print(f"Known DB check: database not found at '{db_path}'. Run python app.py --live once first.")
        return
    db.init_db(db_path)
    known_names = [row[1] for row in db.list_people(db_path, include_empty=True) if row[2] == "known"]
    status = "PASS" if len(known_names) == EXPECTED_KNOWN_COUNT and len(set(known_names)) == EXPECTED_KNOWN_COUNT else "FAIL"
    print(f"Known DB check [{status}]: {len(known_names)} known row(s), {len(set(known_names))} unique name(s) (expected {EXPECTED_KNOWN_COUNT}).")

def print_measure_report(stats, known_people, every_n, baseline):
    """Print the full --measure summary lines for one run."""
    print(f"[{'BASELINE' if baseline else 'FINAL'}] Analysed {stats['frames']}/{stats['video_frames']} frame(s) (every {every_n}, max_missed={max_missed_for(every_n)}).")
    summarize_recall_and_boxes(stats)
    summarize_recognition_and_cards(stats, known_people)
    if stats["has_gt"]:
        summarize_all_gt_single(stats["all_gt_single"], {n for _, n, _ in known_people})
    summarize_tracks(stats); summarize_speed(stats); summarize_visits(stats, known_people)

def measure_one_mode(detector, recognizer, sequence_folders, every_n, baseline, confirm_n=None):
    """Run --measure in a clean temporary DB so data/app.db is never modified."""
    global CONFIRM_GOOD_FACES
    orig_confirm, orig_dir, temp_dir = CONFIRM_GOOD_FACES, DATA_FOLDER, tempfile.mkdtemp()
    if confirm_n is not None:
        CONFIRM_GOOD_FACES = confirm_n
    try:
        set_active_data_dir(temp_dir)
        ensure_data_folders(); db.init_db(DB_PATH)
        known_people = sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer)
        stats = collect_measure_samples(sequence_folders, GROUNDTRUTH_XML_DIR, detector, recognizer, known_people, every_n, baseline)
    finally:
        set_active_data_dir(orig_dir)
        CONFIRM_GOOD_FACES = orig_confirm
        shutil.rmtree(temp_dir)
    print_measure_report(stats, known_people, every_n, baseline)

def run_measure(clip_name=None, every_n=None, baseline=False, confirm_n=None):
    """Run --measure on the chosen CLIP_FILE (or --clip name) with frozen constants."""
    target_clip = clip_name or CLIP_FILE
    if target_clip not in CLIP_SEQUENCES:
        print(f"Error: no ChokePoint sequence mapping for '{target_clip}' in CLIP_SEQUENCES.")
        raise SystemExit(1)
    print(f"Clip selected: {target_clip}" + (f" (confirm={confirm_n})" if confirm_n else ""))
    check_known_people_db(DB_PATH)
    detector, recognizer = faces.load_models(DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH, DETECT_SCORE, DNN_THREADS)
    eff_n = 1 if baseline and every_n is None else (every_n or ANALYSE_EVERY_N_FRAMES)
    measure_one_mode(detector, recognizer, CLIP_SEQUENCES[target_clip], eff_n, baseline, confirm_n)

def parse_measure_args(argv):
    """Return (clip_name, every_n, baseline, confirm_n) from CLI flags."""
    clip = argv[argv.index("--clip") + 1] if "--clip" in argv and len(argv) > argv.index("--clip") + 1 else None
    if clip is None and "--measure" in argv:
        idx = argv.index("--measure")
        if len(argv) > idx + 1 and not argv[idx + 1].startswith("--"):
            clip = argv[idx + 1]
    every_n = int(argv[argv.index("--every") + 1]) if "--every" in argv and len(argv) > argv.index("--every") + 1 else None
    confirm_n = int(argv[argv.index("--confirm") + 1]) if "--confirm" in argv and len(argv) > argv.index("--confirm") + 1 else None
    return clip, every_n, ("--baseline" in argv), confirm_n

def build_crop_grid(crops, title):
    """Arrange up to REVIEW_MAX_CROPS square face thumbnails under a title banner."""
    rows = max(1, (len(crops) + REVIEW_GRID_COLS - 1) // REVIEW_GRID_COLS)
    canvas = np.zeros((REVIEW_HEADER_HEIGHT + rows * REVIEW_CROP_SIZE, REVIEW_GRID_COLS * REVIEW_CROP_SIZE, 3), dtype=np.uint8)
    cv2.putText(canvas, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    for idx, crop in enumerate(crops[:REVIEW_MAX_CROPS]):
        r, c = divmod(idx, REVIEW_GRID_COLS)
        y0, x0 = REVIEW_HEADER_HEIGHT + r * REVIEW_CROP_SIZE, c * REVIEW_CROP_SIZE
        canvas[y0:y0 + REVIEW_CROP_SIZE, x0:x0 + REVIEW_CROP_SIZE] = cv2.resize(crop, (REVIEW_CROP_SIZE, REVIEW_CROP_SIZE))
    return canvas

def save_review_outputs(review_dir, cards_info, crops_by_id, visits_by_id, merges):
    """Write Unknown/Known crop grids, merges.txt, and merges/ images inside review_dir."""
    merges_dir = os.path.join(review_dir, "merges")
    os.makedirs(review_dir, exist_ok=True)
    os.makedirs(merges_dir, exist_ok=True)
    for pid, (name, kind) in cards_info.items():
        if pid in crops_by_id:
            img = build_crop_grid(crops_by_id[pid], f"{name} ({visits_by_id.get(pid, 1)} visits)")
            cv2.imwrite(os.path.join(review_dir, f"{kind}_{name.replace(' ', '_')}.jpg"), img)
    with open(os.path.join(review_dir, "merges.txt"), "w", encoding="utf-8") as f:
        for idx, (t_sec, keep_n, drop_n, sc, pair_img) in enumerate(merges, start=1):
            f.write(f"{t_sec:.1f}s | {drop_n} -> {keep_n} | score={sc:.2f} | seen_together=False\n")
            cv2.imwrite(os.path.join(merges_dir, f"merge_{idx}_{keep_n.replace(' ', '_')}_{drop_n.replace(' ', '_')}.jpg"), pair_img)

def collect_review_crop(frame, face, pid, clip_s, crops_by_id, visits_by_id, last_visit_s):
    """Save a face crop and increment visit count when absent > VISIT_GAP_SECONDS."""
    x, y, w, h = max(0, int(face[0])), max(0, int(face[1])), int(face[2]), int(face[3])
    crop = frame[y:y + h, x:x + w]
    if pid not in last_visit_s or (clip_s - last_visit_s[pid]) > VISIT_GAP_SECONDS:
        visits_by_id[pid] = visits_by_id.get(pid, 0) + 1
        if crop.size > 0 and len(crops_by_id.setdefault(pid, [])) < REVIEW_MAX_CROPS:
            crops_by_id[pid].append(crop.copy())
    last_visit_s[pid] = clip_s

def run_review(clip_name=None, confirm_n=None):
    """Run current pipeline on clip_name and write visual review grids to data/review/."""
    global CONFIRM_GOOD_FACES
    target = clip_name or CLIP_FILE
    if target not in CLIP_SEQUENCES:
        raise SystemExit(f"Error: no ChokePoint sequence mapping for '{target}'.")
    detector, recognizer = faces.load_models(DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH, DETECT_SCORE, DNN_THREADS)
    orig_c, orig_dir, temp_dir = CONFIRM_GOOD_FACES, DATA_FOLDER, tempfile.mkdtemp()
    if confirm_n is not None:
        CONFIRM_GOOD_FACES = confirm_n
    out_dir = os.path.join(REVIEW_FOLDER, f"confirm_{confirm_n}") if confirm_n is not None else REVIEW_FOLDER
    try:
        set_active_data_dir(temp_dir); ensure_data_folders(); db.init_db(DB_PATH)
        run_review_loop(CLIP_SEQUENCES[target], detector, recognizer, sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer), out_dir)
    finally:
        set_active_data_dir(orig_dir); CONFIRM_GOOD_FACES = orig_c; shutil.rmtree(temp_dir)

def run_review_loop(folders, detector, recognizer, known, out_dir=REVIEW_FOLDER):
    """Execute detection/tracking over folders and save review grids to out_dir."""
    state = {"known": known, "unknown": [], "clothes": [], "last_seen": {}, "appear_seen": {}, "tracks": [], "every_n": ANALYSE_EVERY_N_FRAMES}
    crops_by_id, visits_by_id, last_v, cards, strict_at_confirm, merges, last_m, f_idx = {}, {}, {}, {}, {}, [], 0.0, 0
    for folder in folders:
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith((".jpg", ".jpeg", ".png")): continue
            f_idx += 1
            if (f_idx - 1) % ANALYSE_EVERY_N_FRAMES != 0: continue
            frame = cv2.imread(os.path.join(folder, fn))
            if frame is None: continue
            step_review_frame(frame, f_idx / MEASURE_FPS, detector, recognizer, state, crops_by_id, visits_by_id, last_v, cards, strict_at_confirm)
            last_m = run_review_merges(f_idx / MEASURE_FPS, last_m, state["unknown"], state["clothes"], state["tracks"], crops_by_id, visits_by_id, cards, merges)
    save_review_outputs(out_dir, cards, crops_by_id, visits_by_id, merges)
    print_review_summary(cards, merges, strict_at_confirm, visits_by_id, out_dir)

def print_review_summary(cards, merges, strict_at_confirm, visits_by_id, out_dir):
    """Print card and merge summary lines at the end of --review."""
    unk = [(pid, n) for pid, (n, k) in cards.items() if k == "unknown"]
    print(f"Confirm={CONFIRM_GOOD_FACES}: {len(cards)} total cards ({len(unk)} Unknown), {len(merges)} merge(s) -> {out_dir}/")
    for pid, name in sorted(unk, key=lambda x: x[1]):
        print(f"   {name}: confirmed with {strict_at_confirm.get(pid, 0)} strict faces ({visits_by_id.get(pid, 1)} visits)")

def review_on_face(ctx, frame, face, track, decided_id, fp_dt, pre):
    """Collect review crops and confirmation counts for one decided track face."""
    clip_s, crops_by_id, visits_by_id, last_v, cards, strict_at_confirm = ctx
    if decided_id is None:
        return
    if decided_id not in cards and not track["is_known"]:
        strict_at_confirm[decided_id] = len(track["strict_votes"])
    cards[decided_id] = (track["person_name"], "known" if track["is_known"] else "unknown")
    collect_review_crop(frame, face, decided_id, clip_s, crops_by_id, visits_by_id, last_v)

def step_review_frame(frame, clip_s, detector, recognizer, state, crops_by_id, visits_by_id, last_v, cards, strict_at_confirm):
    """Process one analysed frame for --review using the shared per-frame pipeline."""
    hooks = {"ctx": (clip_s, crops_by_id, visits_by_id, last_v, cards, strict_at_confirm), "on_face": review_on_face}
    step_frame_pipeline(frame, clip_s, detector, recognizer, state, draw=False, save_appearances=False, hooks=hooks)

def run_review_merges(clip_s, last_m, unknown, clothes, tracks, crops_by_id, visits_by_id, cards, merges):
    """Run periodic Unknown merges during --review and capture side-by-side images."""
    if clip_s - last_m < MERGE_EVERY_SECONDS:
        return last_m
    id_by_name = {name: pid for pid, (name, _) in cards.items()}
    for keep_n, drop_n, sc in maybe_merge_unknowns(unknown, clothes, tracks):
        kid, did = id_by_name.get(keep_n), id_by_name.get(drop_n)
        if kid in crops_by_id and did in crops_by_id:
            pair = np.hstack([build_crop_grid(crops_by_id[kid], f"{keep_n} (s={sc:.2f})"), build_crop_grid(crops_by_id[did], f"{drop_n} (seen=No)")])
            merges.append((clip_s, keep_n, drop_n, sc, pair))
            crops_by_id[kid] = (crops_by_id[kid] + crops_by_id.pop(did))[:REVIEW_MAX_CROPS]
            visits_by_id[kid] = visits_by_id.get(kid, 0) + visits_by_id.pop(did, 0)
            cards.pop(did, None)
    return clip_s
def set_live_viewer(delta):
    """Adjust active /live viewer count safely under frame_lock."""
    global active_live_viewers
    with frame_lock:
        active_live_viewers = max(0, active_live_viewers + delta)

def has_live_viewers():
    """Return True when at least one client is streaming /live."""
    with frame_lock:
        return active_live_viewers > 0

def resize_for_preview(frame, max_width):
    """Return a copy scaled to at most max_width pixels wide and its width scale."""
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame.copy(), 1.0
    pw, ph = max_width, max(1, int(round(h * (max_width / float(w)))))
    return cv2.resize(frame, (pw, ph), interpolation=cv2.INTER_AREA), pw / float(w)

def render_preview_if_due(frame, tracks, fps_val, t_now, last_pv_t, has_viewer):
    """Draw tracks and encode a <=640px JPEG at <=LIVE_PREVIEW_FPS only while watched."""
    if not has_viewer or (last_pv_t >= 0.0 and 0.0 <= (t_now - last_pv_t) < (1.0 / LIVE_PREVIEW_FPS)):
        return last_pv_t, None
    t_dr = time.perf_counter()
    preview, scale = resize_for_preview(frame, LIVE_PREVIEW_MAX_WIDTH)
    draw_cached_tracks(preview, tracks, scale); draw_fps(preview, fps_val)
    prof_add("draw", time.perf_counter() - t_dr)
    t_jpg = time.perf_counter()
    encoded_ok, jpeg_buffer = cv2.imencode(".jpg", preview)
    prof_add("JPEG", time.perf_counter() - t_jpg)
    return t_now, (jpeg_buffer.tobytes() if encoded_ok else None)

def set_latest_jpeg(jpeg):
    """Store encoded preview JPEG bytes cleanly under frame_lock."""
    global latest_jpeg_bytes
    if jpeg is not None:
        with frame_lock:
            latest_jpeg_bytes = jpeg

def remove_file_if_exists(rel_or_abs, base_dir=""):
    """Remove rel_or_abs file cleanly if it exists and return True when deleted."""
    if not rel_or_abs:
        return False
    path = rel_or_abs if not base_dir else os.path.join(base_dir, rel_or_abs)
    if os.path.isfile(path):
        os.remove(path)
        return True
    return False

def data_dir_size_bytes(folder):
    """Return total byte size of all files under folder."""
    total = 0
    for root, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total

def purge_unknown_in_memory(drop_ids, unknown_people, unknown_clothes, tracks):
    """Remove expired or evicted Unknown IDs from in-memory vectors and tracks."""
    if not drop_ids:
        return
    unknown_people[:] = [r for r in unknown_people if r[0] not in drop_ids]
    unknown_clothes[:] = [r for r in unknown_clothes if r[0] not in drop_ids]
    faces.invalidate_index(unknown_people); faces.invalidate_index(unknown_clothes)
    for track in tracks:
        if track["person_id"] in drop_ids:
            reset_track_identity(track)

def file_mtime_or_zero(data_dir, rel_path):
    """Return file mtime in epoch seconds or 0.0 when missing."""
    if not rel_path:
        return 0.0
    try:
        return os.path.getmtime(os.path.join(data_dir, rel_path))
    except OSError:
        return 0.0

def prune_by_age(data_dir, cutoff_ts, unknown_people, unknown_clothes, tracks):
    """Delete frames older than cutoff_ts and Unknowns with no visit since cutoff_ts."""
    removed_files = 0
    for rel_path in db.delete_old_appearances(DB_PATH, cutoff_ts):
        if remove_file_if_exists(rel_path, data_dir):
            removed_files += 1
    drop_ids = set()
    for pid, crop, clothes_crop, last_ts in db.list_unknown_retention_candidates(DB_PATH):
        latest_ts = max(last_ts, file_mtime_or_zero(data_dir, crop), file_mtime_or_zero(data_dir, clothes_crop))
        if latest_ts < cutoff_ts:
            remove_file_if_exists(crop, data_dir); remove_file_if_exists(clothes_crop, data_dir)
            db.delete_person(DB_PATH, pid); drop_ids.add(pid)
    purge_unknown_in_memory(drop_ids, unknown_people, unknown_clothes, tracks)
    return removed_files, len(drop_ids)

def prune_oldest_frames_step(data_dir):
    """Delete up to 50 oldest appearance snapshot files and return bytes freed or count."""
    rows = db.list_oldest_appearance_frames(DB_PATH, 50)
    cleared_ids, count = [], 0
    for aid, rel_path in rows:
        if remove_file_if_exists(rel_path, data_dir):
            count += 1
        cleared_ids.append(aid)
    db.clear_appearance_frames(DB_PATH, cleared_ids)
    return count

def prune_by_size(data_dir, limit_bytes, unknown_people, unknown_clothes, tracks):
    """Delete oldest frames then oldest Unknowns (never Known) until under limit_bytes."""
    files_del, people_del = 0, 0
    while data_dir_size_bytes(data_dir) > limit_bytes:
        freed_frames = prune_oldest_frames_step(data_dir)
        files_del += freed_frames
        if freed_frames > 0:
            continue
        oldest = db.list_unknown_retention_candidates(DB_PATH)
        if not oldest:
            break
        pid, crop, clothes_crop, _ = oldest[0]
        remove_file_if_exists(crop, data_dir); remove_file_if_exists(clothes_crop, data_dir)
        db.delete_person(DB_PATH, pid)
        purge_unknown_in_memory({pid}, unknown_people, unknown_clothes, tracks)
        people_del += 1
    return files_del, people_del

def run_retention_job(data_dir, unknown_people, unknown_clothes, tracks, max_days=RETENTION_DAYS, max_gb=DATA_LIMIT_GB):
    """Enforce retention age and disk limit on saved frames and Unknown cards."""
    cutoff_ts = time.time() - max_days * SECONDS_PER_DAY
    f_age, p_age = prune_by_age(data_dir, cutoff_ts, unknown_people, unknown_clothes, tracks)
    f_size, p_size = prune_by_size(data_dir, int(max_gb * BYTES_PER_GB), unknown_people, unknown_clothes, tracks)
    if f_age or p_age or f_size or p_size:
        log_msg("info", f"Retention pruned {f_age + f_size} frame(s) and {p_age + p_size} Unknown(s) (size={data_dir_size_bytes(data_dir) / BYTES_PER_MB:.1f} MB).")

def wait_or_stop(seconds, stop_event, reader_stop=None):
    """Sleep in short slices until seconds elapse or any stop event triggers."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        if (stop_event is not None and stop_event.is_set()) or (reader_stop is not None and reader_stop.is_set()):
            return True
        time.sleep(min(0.25, max(0.01, deadline - time.time())))
    return False

def handle_stream_read_failure(source, capture, is_rtsp, backoff, stop_event, reader_stop):
    """Handle EOF/disconnect: loop local files or back off and reconnect RTSP."""
    if not is_rtsp:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        return capture, backoff
    if capture is not None:
        capture.release()
    inc_health("reconnects")
    set_live_status(state="reconnecting", source=source, error=f"Camera disconnected; retrying in {backoff:.0f}s.")
    log_msg("warning", f"RTSP disconnected/empty ({source}); reconnecting in {backoff:.0f}s.")
    if wait_or_stop(backoff, stop_event, reader_stop):
        return None, backoff
    return None, min(backoff * 2.0, RECONNECT_MAX_BACKOFF_SECONDS)

def read_next_frame_step(capture, source, is_rtsp, backoff, stop_event, reader_stop):
    """Open capture if needed, read one frame, and handle reconnect backoff."""
    if capture is None:
        capture = try_open_video(source)
        if capture is None:
            return handle_stream_read_failure(source, None, is_rtsp, backoff, stop_event, reader_stop) + (None,)
    read_ok, frame = capture.read()
    if not read_ok:
        return handle_stream_read_failure(source, capture, is_rtsp, backoff, stop_event, reader_stop) + (None,)
    if get_live_status()["state"] != "running":
        set_live_status(state="running", source=source, error="")
        log_msg("info", f"Stream connected: {source}")
    return capture, RECONNECT_INITIAL_SECONDS, frame

def read_frames_loop(source, is_rtsp, stop_event=None, reader_stop=None):
    """Drain frames continuously with exponential-backoff reconnect for RTSP."""
    global latest_raw_frame, latest_raw_time
    capture, backoff = None, RECONNECT_INITIAL_SECONDS
    try:
        while (stop_event is None or not stop_event.is_set()) and (reader_stop is None or not reader_stop.is_set()):
            capture, backoff, frame = read_next_frame_step(capture, source, is_rtsp, backoff, stop_event, reader_stop)
            if frame is not None:
                with raw_frame_lock:
                    latest_raw_frame, latest_raw_time = frame, time.time()
    finally:
        if capture is not None:
            capture.release()

def next_raw_frame():
    """Return (frame_copy, read_time, newest_read_time) or (None, 0.0, 0.0)."""
    with raw_frame_lock:
        if latest_raw_frame is None:
            return None, 0.0, 0.0
        return latest_raw_frame.copy(), latest_raw_time, latest_raw_time

def report_fps(fps_frame_count, window_start_time, frames_per_second):
    """Update and print frames per second once per FPS_REPORT_SECONDS window."""
    elapsed = time.time() - window_start_time
    if elapsed >= FPS_REPORT_SECONDS:
        frames_per_second = fps_frame_count / elapsed
        print(f"FPS: {frames_per_second:.1f}")
        return 0, time.time(), frames_per_second
    return fps_frame_count, window_start_time, frames_per_second

def start_reader_thread(source, is_rtsp, stop_event):
    """Spawn a new reader daemon thread with its own reader_stop event."""
    reader_stop = threading.Event()
    threading.Thread(target=read_frames_loop, args=(source, is_rtsp, stop_event, reader_stop), daemon=True).start()
    return reader_stop

def setup_video_state(source, stop_event=None):
    """Load models, database fingerprints, and start the background frame reader."""
    global latest_raw_frame, latest_raw_time, stream_ended
    stream_ended, latest_raw_frame, latest_raw_time = False, None, 0.0
    reset_health_metrics()
    with status_lock:
        pending_live_updates.clear()
    set_live_status(state="connecting", source=source, error="")
    ensure_data_folders(); db.init_db(DB_PATH)
    detector, recognizer = faces.load_models(DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH, DETECT_SCORE, DNN_THREADS)
    known_people = sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer)
    unknown_people = db.load_fingerprints_by_kind(DB_PATH, "unknown", source="face")
    unknown_clothes = db.load_fingerprints_by_kind(DB_PATH, "unknown", source="clothes")
    is_rtsp = source.startswith("rtsp://")
    if not is_rtsp:
        open_video(source).release()
    clip_duration = get_clip_duration(CLIP_FILE) if is_rtsp else 0.0
    reader_stop = start_reader_thread(source, is_rtsp, stop_event)
    set_live_status(state="running", source=source, error="")
    return detector, recognizer, known_people, unknown_people, unknown_clothes, is_rtsp, clip_duration, reader_stop

def run_video_thread(source, stop_event=None):
    """Run video_loop and update live_status if opening the stream fails."""
    try:
        video_loop(source, stop_event)
    except SystemExit:
        hint = "Start MediaMTX and FFmpeg first, then click Retry." if source.startswith("rtsp://") else f"Make sure '{source}' exists."
        set_live_status(state="error", source=source, error=f"Could not open '{source}'. {hint}")
    except Exception as exc:
        traceback.print_exc()
        set_live_status(state="error", source=source, error=str(exc))

def prune_time_dict(cache, now_s, max_age):
    """Drop stale entries older than max_age and bound size at MAX_CACHE_ENTRIES."""
    for k in [k for k, t in cache.items() if abs(now_s - t) > max_age]:
        del cache[k]
    if len(cache) > MAX_CACHE_ENTRIES:
        keep_keys = sorted(cache, key=cache.get, reverse=True)[:MAX_CACHE_ENTRIES]
        kept = {k: cache[k] for k in keep_keys}
        cache.clear(); cache.update(kept)

def cap_unique_people_list(items, max_people):
    """Keep at most max_people most-recent unique person IDs in an in-memory vector list."""
    seen, keep_ids = [], set()
    for pid, _, _ in reversed(items):
        if pid not in keep_ids:
            keep_ids.add(pid); seen.append(pid)
            if len(seen) >= max_people:
                break
    if len({p[0] for p in items}) > len(keep_ids):
        items[:] = [row for row in items if row[0] in keep_ids]
        faces.invalidate_index(items)

def run_periodic_merge(clip_seconds, last_merge, unknown_people, unknown_clothes, tracks, caches=None):
    """Trigger recent/nightly Unknown merges and bound runtime memory caches."""
    if clip_seconds < last_merge:
        last_merge = 0.0
    if clip_seconds - last_merge >= MERGE_EVERY_SECONDS:
        full_due = (clip_seconds // NIGHTLY_MERGE_SECONDS) > (last_merge // NIGHTLY_MERGE_SECONDS)
        maybe_merge_unknowns(unknown_people, unknown_clothes, tracks, recent_only=not full_due)
        if caches is not None:
            prune_time_dict(caches[0], clip_seconds, CLOTHES_MEMORY_SECONDS)
            prune_time_dict(caches[1], clip_seconds, NEW_APPEARANCE_GAP_SECONDS)
        cap_unique_people_list(unknown_clothes, MAX_CLOTHES_PEOPLE)
        cap_unique_people_list(unknown_people, MAX_IN_MEMORY_UNKNOWNS)
        return clip_seconds
    return last_merge

def read_cpu_core_pct():
    """Return process CPU usage as % of one core via psutil, priming on first call."""
    global _psutil_proc
    if _psutil_proc is None:
        import psutil
        _psutil_proc = psutil.Process()
        _psutil_proc.cpu_percent()
    return _psutil_proc.cpu_percent()

def read_memory_mb():
    """Return resident process memory in megabytes via psutil."""
    read_cpu_core_pct()
    return _psutil_proc.memory_info().rss / float(BYTES_PER_MB)

def maybe_print_health(start_t, last_h, h_count, frame_t, tracks):
    """Update health metrics and print [HEALTH] line once per STATS_EVERY_SECONDS."""
    now, interval = time.time(), (health_every_override or STATS_EVERY_SECONDS)
    if now - last_h < interval:
        return last_h, h_count
    with raw_frame_lock:
        newest_t = latest_raw_time
    lag, afps = max(0.0, newest_t - frame_t), h_count / max(now - last_h, 1e-6)
    with status_lock:
        health_metrics.update({"analysed_fps": round(afps, 2), "lag": round(lag, 3), "tracks": len(tracks), "last_frame_t": newest_t})
    cards = len(db.list_people(DB_PATH))
    extra = f" | cpu_core={read_cpu_core_pct():.1f}%" if health_every_override is not None else ""
    log_msg("info", f"[HEALTH] elapsed={now - start_t:.0f}s | analysed_fps={afps:.1f} | lag={lag:.2f}s | cards={cards} | tracks={len(tracks)}{extra}")
    return now, 0

def safe_live_handle(frame, detector, recognizer, known_people, unknown_people, unknown_clothes, unknown_seen, last_seen, tracks, clip_seconds, motion_state):
    """Run one live per-frame pipeline step inside a broad safety try/except."""
    try:
        handle_frame(frame, detector, recognizer, known_people, unknown_people, unknown_clothes, unknown_seen, last_seen, tracks, clip_seconds, motion_state, False)
    except Exception:
        traceback.print_exc()
        inc_health("errors")
        log_msg("error", "Per-frame exception in live loop (continuing)", exc_info=True)

def check_stream_stall(source, is_rtsp, reader_stop, last_kick, stop_event):
    """Restart the frame reader thread when a running RTSP stream stalls >= STALL_SECONDS."""
    if not is_rtsp or get_live_status()["state"] != "running":
        return reader_stop, last_kick
    with raw_frame_lock:
        newest_t = latest_raw_time
    if newest_t > 0.0 and (time.time() - newest_t) >= STALL_SECONDS and (time.time() - last_kick) >= STALL_SECONDS:
        inc_health("stalls")
        log_msg("warning", f"RTSP stalled (>={STALL_SECONDS:.0f}s without frames); restarting reader.")
        set_live_status(state="reconnecting", source=source, error="Stream stalled; reconnecting.")
        reader_stop.set()
        with raw_frame_lock:
            global latest_raw_frame
            latest_raw_frame = None
        return start_reader_thread(source, is_rtsp, stop_event), time.time()
    return reader_stop, last_kick

def flush_open_visits(frame, tracks, appear_seen, clip_seconds):
    """Save a closing appearance for any decided active track on clean shutdown."""
    for track in tracks:
        pid = track.get("person_id")
        if pid is None:
            continue
        prev = appear_seen.get(pid)
        if prev is None or abs(clip_seconds - prev) >= NEW_APPEARANCE_GAP_SECONDS:
            fpath = save_full_frame(frame, pid, clip_seconds) if frame is not None else ""
            db.add_appearance(DB_PATH, pid, clip_seconds, fpath)
            appear_seen[pid] = clip_seconds

def clean_shutdown_live(last_frame, tracks, appear_seen, unknown_people, unknown_clothes, reader_stop, clip_seconds):
    """Stop reader, save open visits, merge recent Unknowns, and checkpoint WAL."""
    reader_stop.set()
    flush_open_visits(last_frame, tracks, appear_seen, clip_seconds)
    maybe_merge_unknowns(unknown_people, unknown_clothes, tracks, recent_only=True)
    db.checkpoint_wal(DB_PATH)
    log_msg("info", "Clean live shutdown finished (open visits saved, WAL checkpointed).")

def live_frame_step(frame, frame_t, raw_n, t0, clip_dur, is_rtsp, state):
    """Run periodic analysis, merge, health check, retention, and preview for one live frame."""
    det, rec, known, unknown, clothes, unk_seen, last_seen, tracks, mot = state["ctx"]
    clip_s = ((time.time() - t0) % max(clip_dur, 1.0)) if is_rtsp else (time.time() - t0)
    if (raw_n - 1) % ANALYSE_EVERY_N_FRAMES == 0:
        apply_live_updates(known, unknown, clothes, tracks)
        safe_live_handle(frame, det, rec, known, unknown, clothes, unk_seen, last_seen, tracks, clip_s, mot)
        state["last_m"] = run_periodic_merge(time.time() - t0, state["last_m"], unknown, clothes, tracks, (unk_seen, last_seen))
        state["last_h"], state["h_n"] = maybe_print_health(t0, state["last_h"], state["h_n"] + 1, frame_t, tracks)
    if (time.time() - state["last_ret"]) >= RETENTION_CHECK_MINUTES * SECONDS_PER_MINUTE:
        run_retention_job(DATA_FOLDER, unknown, clothes, tracks)
        state["last_ret"] = time.time()
    state["fps_n"], state["win_t"], state["fps"] = report_fps(state["fps_n"] + 1, state["win_t"], state["fps"])
    with status_lock:
        health_metrics.update({"fps": round(state["fps"], 2), "tracks": len(tracks), "lag": round(max(0.0, latest_raw_time - frame_t), 3), "last_frame_t": latest_raw_time})
    state["pv_t"], jpeg = render_preview_if_due(frame, tracks, state["fps"], time.time(), state["pv_t"], has_live_viewers())
    set_latest_jpeg(jpeg)

def video_loop(source, stop_event=None):
    """Run live face recognition with stall watchdog, retention, and clean shutdown."""
    det, rec, known, unknown, clothes, is_rtsp, clip_dur, r_stop = setup_video_state(source, stop_event)
    t0, last_seen, unk_seen, tracks = time.time(), {}, {}, []
    mot = {"prev": None, "hold_until": -1.0, "last_det": -1.0, "last_t": 0.0}
    st = {"ctx": (det, rec, known, unknown, clothes, unk_seen, last_seen, tracks, mot), "fps_n": 0, "win_t": time.time(), "fps": 0.0, "last_m": 0.0, "last_ret": time.time(), "last_h": time.time(), "h_n": 0, "pv_t": -1.0}
    raw_n, kick_t, last_fr = 0, time.time(), None
    try:
        while not stream_ended and (stop_event is None or not stop_event.is_set()):
            frame, frame_t, _ = next_raw_frame()
            r_stop, kick_t = check_stream_stall(source, is_rtsp, r_stop, kick_t, stop_event)
            if frame is None:
                time.sleep(READ_WAIT_SECONDS); continue
            raw_n, last_fr = raw_n + 1, frame
            live_frame_step(frame, frame_t, raw_n, t0, clip_dur, is_rtsp, st)
    finally:
        clean_shutdown_live(last_fr, tracks, last_seen, unknown, clothes, r_stop, time.time() - t0)

def generate_live_frames():
    """Yield multipart JPEG frames at <=LIVE_PREVIEW_FPS while live mode is active."""
    set_live_viewer(1)
    try:
        while active_mode == "live":
            with frame_lock:
                jpeg = latest_jpeg_bytes
            if jpeg is not None:
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            time.sleep(max(STREAM_SLEEP_SECONDS, 1.0 / LIVE_PREVIEW_FPS))
    finally:
        set_live_viewer(-1)

def run_video_file_loop(capture, fps, total_frames, detector, recognizer, state, report_progress):
    """Analyse every Nth frame of capture, run periodic merges, and report progress."""
    frame_index, last_merge, last_report = 0, 0.0, time.time()
    while True:
        read_ok, frame = capture.read()
        if not read_ok:
            break
        frame_index += 1
        clip_seconds = frame_index / fps
        if (frame_index - 1) % ANALYSE_EVERY_N_FRAMES == 0:
            try:
                step_frame_pipeline(frame, clip_seconds, detector, recognizer, state, draw=False, save_appearances=True)
            except Exception:
                traceback.print_exc(); inc_health("errors"); log_msg("error", "Per-frame exception in file loop", exc_info=True)
            last_merge = run_periodic_merge(clip_seconds, last_merge, state["unknown"], state["clothes"], state["tracks"], (state["last_seen"], state["appear_seen"]))
        if report_progress is not None and (time.time() - last_report) >= UPLOAD_PROGRESS_SECONDS:
            report_progress(min(1.0, frame_index / total_frames) if total_frames > 0 else 0.0)
            last_report = time.time()

def process_video_file(path, report_progress=None):
    """Run the full face pipeline over one recorded video file from a clean state."""
    ensure_data_folders(); db.init_db(DB_PATH); db.clear_runtime_data(DB_PATH)
    detector, recognizer = faces.load_models(DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH, DETECT_SCORE, DNN_THREADS)
    known_people = sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer)
    state = {"known": known_people, "unknown": [], "clothes": [], "last_seen": {}, "appear_seen": {}, "tracks": [], "every_n": ANALYSE_EVERY_N_FRAMES}
    capture = open_video(path)
    fps = valid_video_fps(capture)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    try:
        run_video_file_loop(capture, fps, total_frames, detector, recognizer, state, report_progress)
    finally:
        capture.release()
    state["tracks"].clear(); state["appear_seen"].clear(); state["last_seen"].clear()
    maybe_merge_unknowns(state["unknown"], state["clothes"], state["tracks"], recent_only=False)
    for lst in (state["known"], state["unknown"], state["clothes"]):
        faces.invalidate_index(lst)
    if report_progress is not None:
        report_progress(1.0)

def check_ffmpeg_on_path():
    """Return True if ffmpeg is on PATH, printing a clear warning when missing."""
    if shutil.which("ffmpeg") is not None:
        return True
    print("Error: ffmpeg was not found on PATH. Video uploads will return an error.")
    return False

def valid_video_fps(capture):
    """Return a valid positive FPS from capture, falling back to DEFAULT_CLIP_FPS."""
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    return fps if MIN_VIDEO_FPS <= fps <= MAX_VIDEO_FPS else DEFAULT_CLIP_FPS

def convert_upload_with_ffmpeg(original_path, output_path):
    """Transcode original_path to CFR H.264 yuv420p MP4 with 1s keyframes and no audio."""
    cap = cv2.VideoCapture(original_path)
    fps = valid_video_fps(cap) if cap.isOpened() else DEFAULT_CLIP_FPS
    cap.release()
    gop = max(1, round(fps * UPLOAD_KEYFRAME_SECONDS))
    cmd = [
        "ffmpeg", "-y", "-i", original_path,
        "-c:v", UPLOAD_VIDEO_CODEC, "-pix_fmt", UPLOAD_PIXEL_FORMAT, "-an",
        "-fps_mode", "cfr", "-r", f"{fps:.3f}", "-g", str(gop),
        "-movflags", "+faststart", output_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stderr)
        raise RuntimeError("ffmpeg failed to convert the uploaded video.")

def get_upload_status():
    """Return a thread-safe copy of the current upload processing status."""
    with status_lock:
        return dict(upload_status)

def set_upload_status(**fields):
    """Update one or more fields of upload_status under status_lock."""
    with status_lock:
        upload_status.update(fields)

def report_upload_progress(progress):
    """Update upload_status progress during process_video_file."""
    set_upload_status(progress=round(float(progress), 4))

def cleanup_failed_upload(original_path, output_path):
    """Remove temporary original file and partial output video after a failed job."""
    if original_path and os.path.exists(original_path):
        os.remove(original_path)
    if get_upload_status()["state"] == "converting" and os.path.exists(output_path):
        os.remove(output_path)

def run_upload_job(original_path):
    """Convert the uploaded video, run process_video_file, and update upload_status."""
    output_path = os.path.join(UPLOAD_DATA_DIR, UPLOAD_OUTPUT_NAME)
    try:
        convert_upload_with_ffmpeg(original_path, output_path)
        if os.path.exists(original_path):
            os.remove(original_path)
        set_upload_status(state="analysing", progress=0.0, duration=get_clip_duration(output_path))
        process_video_file(output_path, report_upload_progress)
        set_upload_status(state="done", progress=1.0)
    except Exception as exc:
        traceback.print_exc()
        cleanup_failed_upload(original_path, output_path)
        set_upload_status(state="failed", error=str(exc))

def uploaded_file_size(file_obj):
    """Return the byte size of an uploaded FileStorage stream without saving it."""
    stream = file_obj.stream
    pos = stream.tell()
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(pos)
    return size

def validate_upload_file(file_obj):
    """Validate uploaded filename, extension, non-empty size, and MAX_UPLOAD_MB limit."""
    display_name = os.path.basename(file_obj.filename.replace("\\", "/"))
    ext = os.path.splitext(display_name)[1].lower().lstrip(".")
    if not display_name or ext not in ALLOWED_EXTENSIONS:
        return None, ({"error": f"Unsupported file extension '.{ext}'."}, 400)
    size = uploaded_file_size(file_obj)
    if size == 0:
        return None, ({"error": "Uploaded file is empty."}, 400)
    if size > MAX_UPLOAD_MB * BYTES_PER_MB:
        return None, ({"error": f"Uploaded file exceeds {MAX_UPLOAD_MB} MB limit."}, 413)
    return (file_obj, display_name, ext), None

def validate_upload_request():
    """Validate upload mode, ffmpeg, busy state, and multipart 'video' file."""
    if active_mode != "upload":
        return None, ({"error": "Upload is only available in --upload mode."}, 404)
    if shutil.which("ffmpeg") is None:
        return None, ({"error": "ffmpeg is not installed or not on PATH."}, 500)
    if get_upload_status()["state"] in ("converting", "analysing"):
        return None, ({"error": "busy"}, 409)
    file_obj = request.files.get("video")
    if file_obj is None or not file_obj.filename:
        return None, ({"error": "No video file provided in field 'video'."}, 400)
    return validate_upload_file(file_obj)

def clear_upload_storage():
    """Clear upload SQLite rows and media files without unlinking open DB/log handles."""
    db.init_db(DB_PATH)
    db.clear_all_tables(DB_PATH)
    for sub in ("faces", "frames", "clothes"):
        shutil.rmtree(os.path.join(UPLOAD_DATA_DIR, sub), ignore_errors=True)
    for name in os.listdir(UPLOAD_DATA_DIR):
        if name == UPLOAD_OUTPUT_NAME or name.startswith("original."):
            remove_file_if_exists(name, UPLOAD_DATA_DIR)
    ensure_data_folders()

def start_upload_job(file_obj, display_name, ext):
    """Reset upload data, save original.<ext>, start worker thread, and return Flask response."""
    with status_lock:
        if upload_status["state"] in ("converting", "analysing"):
            return jsonify({"error": "busy"}), 409
        upload_status.update({"state": "converting", "progress": 0.0, "display_name": display_name, "duration": 0.0, "error": ""})
    original_path = os.path.join(UPLOAD_DATA_DIR, f"original.{ext}")
    try:
        clear_upload_storage()
        file_obj.save(original_path)
    except Exception as exc:
        traceback.print_exc()
        cleanup_failed_upload(original_path, os.path.join(UPLOAD_DATA_DIR, UPLOAD_OUTPUT_NAME))
        set_upload_status(state="failed", error=str(exc))
        return jsonify({"error": str(exc)}), 500
    threading.Thread(target=run_upload_job, args=(original_path,), daemon=True).start()
    return jsonify({"ok": True})

def get_live_status():
    """Return a thread-safe copy of the current live stream status."""
    with status_lock:
        return dict(live_status)

def set_live_status(**fields):
    """Update one or more fields of live_status under status_lock."""
    with status_lock:
        live_status.update(fields)

def stop_live_worker():
    """Stop any running live-mode worker thread and clear stale frame buffers."""
    global live_stop_event, live_thread, latest_jpeg_bytes, latest_raw_frame, stream_ended
    if live_stop_event is not None:
        live_stop_event.set()
    stream_ended = True
    if live_thread is not None and live_thread.is_alive():
        live_thread.join(timeout=LIVE_STOP_TIMEOUT_SECONDS)
    live_stop_event, live_thread = None, None
    with frame_lock:
        latest_jpeg_bytes = None
    with raw_frame_lock:
        latest_raw_frame = None
    set_live_status(state="idle", error="")

def start_live_worker(source):
    """Start the background live-mode video thread for source."""
    global live_stop_event, live_thread
    live_stop_event = threading.Event()
    set_live_status(state="connecting", source=source, error="")
    live_thread = threading.Thread(target=run_video_thread, args=(source, live_stop_event), daemon=True)
    live_thread.start()

def activate_mode(mode, source=None):
    """Switch the server cleanly between 'choose', 'live', and 'upload' modes."""
    global active_mode
    if mode not in ("choose", "live", "upload"):
        return {"error": "Invalid mode. Use 'live', 'upload', or 'choose'."}, 400
    with mode_lock:
        if active_mode == "upload" and mode != "upload" and get_upload_status()["state"] in ("converting", "analysing"):
            return {"error": "Cannot switch mode while an upload is processing."}, 409
        stop_live_worker()
        active_mode = mode
        if mode == "upload":
            set_active_data_dir(UPLOAD_DATA_DIR); setup_logger(UPLOAD_DATA_DIR); db.init_db(DB_PATH); ensure_data_folders(); check_ffmpeg_on_path()
        elif mode == "live":
            target_source = (source or "").strip() or VIDEO_SOURCE
            set_active_data_dir(LIVE_DATA_DIR); setup_logger(LIVE_DATA_DIR); db.init_db(DB_PATH); ensure_data_folders(); start_live_worker(target_source)
        return {"mode": active_mode, "source": get_live_status()["source"]}, 200

@web_app.route("/")
def home_page():
    """Serve the single-page web interface."""
    return send_file("index.html")

@web_app.route("/live")
def live_stream():
    """Stream annotated live frames as Motion JPEG when live mode is active."""
    if active_mode != "live":
        return jsonify({"error": "Live stream is only available in live mode."}), 404
    return Response(generate_live_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

def count_known_folders():
    """Return how many enrolled person folders currently exist inside KNOWN_FOLDER."""
    if not os.path.isdir(KNOWN_FOLDER):
        return 0
    return sum(1 for name in os.listdir(KNOWN_FOLDER) if os.path.isdir(os.path.join(KNOWN_FOLDER, name)))

def validate_known_name(raw_name):
    """Validate and sanitize a person name for folder creation and SQLite storage."""
    clean = (raw_name or "").strip()
    if not clean or len(clean) > MAX_KNOWN_NAME_LENGTH:
        return None, f"Name must be 1 to {MAX_KNOWN_NAME_LENGTH} characters."
    if "/" in clean or "\\" in clean or ".." in clean or clean in (".", ".."):
        return None, "Name cannot contain slashes or '..'."
    if clean.lower() == "unknown" or clean.lower().startswith("unknown "):
        return None, "Please pick a real name instead of 'Unknown'."
    return clean, None

def save_padded_face(frame, face, out_path):
    """Save a padded crop around face from frame to out_path and return True on success."""
    fh, fw = frame.shape[:2]
    x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
    px, py = int(w * ENROL_CROP_PADDING_RATIO), int(h * ENROL_CROP_PADDING_RATIO)
    crop = frame[max(0, int(y) - py):min(fh, int(y + h) + py), max(0, int(x) - px):min(fw, int(x + w) + px)]
    return crop.size > 0 and cv2.imwrite(out_path, crop)

def find_matching_face_in_frame(frame, detector, recognizer, face_vectors):
    """Return the detected face in frame best matching face_vectors, or None."""
    detected = faces.detect_faces(detector, frame, MIN_FACE_PIXELS, DETECT_MAX_WIDTH, LANDMARK_REFINE_PAD, LANDMARK_REFINE_MIN_SCALE)
    if not detected:
        return None
    if not face_vectors and len(detected) == 1:
        return detected[0]
    best_face, best_score = None, -1.0
    for face in detected:
        fp = faces.make_fingerprint(recognizer, frame, face)
        score = max((faces.cosine_score(fp, vec) for vec in face_vectors), default=0.0)
        if score > best_score:
            best_face, best_score = face, score
    return best_face if best_score >= UNKNOWN_MATCH_THRESHOLD else None

def save_fallback_enrol_crop(crop_rel_path, out_path):
    """Pad a tight saved face thumbnail so YuNet can re-detect it inside known/."""
    if not crop_rel_path:
        return False
    img = cv2.imread(os.path.join(DATA_FOLDER, crop_rel_path))
    if img is None or img.size == 0:
        return False
    pad = max(img.shape[0], img.shape[1], MIN_PADDED_ENROL_PIXELS) // 2
    padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return cv2.imwrite(out_path, padded)

def save_promoted_photos(person_id, clean_name, face_vectors, crop_path):
    """Save up to MAX_PROMOTE_SAMPLES padded face photos into known/<clean_name>/."""
    person_dir = os.path.join(KNOWN_FOLDER, clean_name)
    os.makedirs(person_dir, exist_ok=True)
    next_idx = len([f for f in os.listdir(person_dir) if f.lower().endswith(".jpg")]) + 1
    detector, recognizer = faces.load_models(DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH, DETECT_SCORE, DNN_THREADS)
    saved = 0
    for _, _, frame_rel in db.list_appearances(DB_PATH, person_id):
        if saved >= MAX_PROMOTE_SAMPLES:
            break
        frame = cv2.imread(os.path.join(DATA_FOLDER, frame_rel)) if frame_rel else None
        face = find_matching_face_in_frame(frame, detector, recognizer, face_vectors) if frame is not None else None
        if face is not None and save_padded_face(frame, face, os.path.join(person_dir, f"sample_{next_idx + saved}.jpg")):
            saved += 1
    if saved == 0:
        save_fallback_enrol_crop(crop_path, os.path.join(person_dir, f"sample_{next_idx}.jpg"))

def queue_live_update(action, drop_id, keep_id, name):
    """Enqueue an in-memory promotion or removal for the running live loop."""
    with status_lock:
        pending_live_updates.append((action, drop_id, keep_id, name))
        if len(pending_live_updates) > MAX_CACHE_ENTRIES:
            del pending_live_updates[:-MAX_CACHE_ENTRIES]

def apply_live_promotion(drop_id, keep_id, new_name, known_people, unknown_people, unknown_clothes, tracks):
    """Move an Unknown's embeddings and active tracks into known_people in memory."""
    moved = [(keep_id, new_name, vec) for pid, _, vec in unknown_people if pid == drop_id]
    known_people.extend(moved)
    unknown_people[:] = [item for item in unknown_people if item[0] != drop_id]
    unknown_clothes[:] = [item for item in unknown_clothes if item[0] != drop_id]
    faces.invalidate_index(unknown_people); faces.invalidate_index(unknown_clothes)
    for track in tracks:
        if track["person_id"] == drop_id:
            track["person_id"], track["person_name"], track["is_known"] = keep_id, new_name, True

def apply_live_updates(known_people, unknown_people, unknown_clothes, tracks):
    """Drain queued promotion/removal updates inside the live video loop thread."""
    with status_lock:
        items = list(pending_live_updates)
        pending_live_updates.clear()
    for action, drop_id, keep_id, name in items:
        if action == "promote":
            apply_live_promotion(drop_id, keep_id, name, known_people, unknown_people, unknown_clothes, tracks)
        elif action == "remove_known":
            known_people[:] = [item for item in known_people if item[0] != drop_id]
            faces.invalidate_index(known_people)
            for track in tracks:
                if track["person_id"] == drop_id:
                    reset_track_identity(track)

@web_app.route("/api/mode", methods=["GET", "POST"])
def api_mode():
    """Get or switch the active server mode ('choose', 'live', or 'upload')."""
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        payload, code = activate_mode(data.get("mode", ""), data.get("source"))
        payload.update({"known_folder": KNOWN_FOLDER, "known_count": count_known_folders()})
        return jsonify(payload), code
    return jsonify({"mode": active_mode, "source": get_live_status()["source"], "known_folder": KNOWN_FOLDER, "known_count": count_known_folders()})

@web_app.route("/api/live_status")
def api_live_status():
    """Return current live/RTSP stream connection status as JSON."""
    return jsonify(get_live_status())

@web_app.route("/api/status")
def api_status():
    """Return current upload processing status as JSON."""
    return jsonify(get_upload_status())

@web_app.route("/api/health")
def api_health():
    """Return 24/7 health metrics (stream, lag, cards, memory, CPU, disk) as JSON."""
    with status_lock:
        m = dict(health_metrics)
    stream = get_live_status()
    known_n, unk_n = db.count_people_by_kind(DB_PATH) if os.path.exists(DB_PATH) else (0, 0)
    uptime = round(time.time() - m["started_at"], 1) if m["started_at"] > 0 else 0.0
    disk_b = data_dir_size_bytes(DATA_FOLDER) if os.path.isdir(DATA_FOLDER) else 0
    return jsonify({
        "status": "ok" if stream["state"] in ("idle", "running") else stream["state"],
        "mode": active_mode, "stream": stream, "uptime_seconds": uptime,
        "fps": m["fps"], "analysed_fps": m["analysed_fps"], "lag_seconds": m["lag"],
        "tracks": m["tracks"], "cards": known_n + unk_n, "known": known_n, "unknown": unk_n,
        "reconnects": m["reconnects"], "stalls": m["stalls"], "errors": m["errors"],
        "cpu_percent": round(read_cpu_core_pct(), 1), "memory_mb": round(read_memory_mb(), 1),
        "disk_bytes": disk_b, "disk_mb": round(disk_b / float(BYTES_PER_MB), 2),
    })

@web_app.route("/api/upload", methods=["POST"])
def api_upload():
    """Accept a multipart 'video' upload and process it in the background."""
    parsed, err = validate_upload_request()
    if err is not None:
        return jsonify(err[0]), err[1]
    return start_upload_job(*parsed)

@web_app.route("/api/people")
def api_people():
    """Return every saved person, crop paths, and appearance count as JSON."""
    rows = db.list_people(DB_PATH)
    return jsonify([{"id": pid, "name": name, "kind": kind, "crop_path": crop, "clothes_crop_path": clothes_crop, "appearances": apps} for pid, name, kind, crop, clothes_crop, apps in rows])

@web_app.route("/api/people/<int:person_id>")
def api_person_detail(person_id):
    """Return one person and all of their recorded appearances as JSON."""
    person_row = next((row for row in db.list_people(DB_PATH) if row[0] == person_id), None)
    if person_row is None:
        return jsonify({"error": "Person not found"}), 404
    apps = [{"id": aid, "clip_seconds": sec, "frame_path": fp} for aid, sec, fp in db.list_appearances(DB_PATH, person_id)]
    return jsonify({"id": person_row[0], "name": person_row[1], "kind": person_row[2], "crop_path": person_row[3], "clothes_crop_path": person_row[4], "appearances": apps})

@web_app.route("/api/people/<int:person_id>/name", methods=["POST"])
def api_name_unknown(person_id):
    """Promote an Unknown person to Known, save padded crops to known/, and sync live state."""
    if active_mode == "upload" and get_upload_status()["state"] in ("converting", "analysing"):
        return jsonify({"error": "Wait for video analysis to finish first."}), 409
    clean_name, err = validate_known_name((request.get_json(silent=True) or {}).get("name"))
    if err is not None:
        return jsonify({"error": err}), 400
    person = db.get_person_by_id(DB_PATH, person_id)
    if person is None:
        return jsonify({"error": "Person not found."}), 404
    if person[2] != "unknown":
        return jsonify({"error": "Only Unknown cards can be promoted here."}), 400
    face_vectors = db.load_person_fingerprints(DB_PATH, person_id, "face")
    save_promoted_photos(person_id, clean_name, face_vectors, person[3])
    existing = db.get_known_by_name(DB_PATH, clean_name)
    target_id = existing[0] if existing else person_id
    db.merge_people(DB_PATH, target_id, person_id) if existing else db.promote_unknown_to_known(DB_PATH, person_id, clean_name)
    if active_mode == "live":
        queue_live_update("promote", person_id, target_id, clean_name)
    return jsonify({"ok": True, "id": target_id, "name": clean_name, "kind": "known", "known_count": count_known_folders()})

@web_app.route("/api/people/<int:person_id>/known", methods=["DELETE"])
def api_remove_known(person_id):
    """Remove a Known person from known/<name>/ and SQLite."""
    if active_mode == "upload" and get_upload_status()["state"] in ("converting", "analysing"):
        return jsonify({"error": "Wait for video analysis to finish first."}), 409
    person = db.get_person_by_id(DB_PATH, person_id)
    if person is None or person[2] != "known":
        return jsonify({"error": "Known person not found."}), 404
    shutil.rmtree(os.path.join(KNOWN_FOLDER, person[1]), ignore_errors=True)
    db.delete_person(DB_PATH, person_id)
    if active_mode == "live":
        queue_live_update("remove_known", person_id, person_id, person[1])
    return jsonify({"ok": True, "known_count": count_known_folders()})

@web_app.route("/clip")
def serve_clip():
    """Serve the active video clip with range support so seeking works in browsers."""
    src = get_live_status()["source"]
    live_clip = src if (active_mode == "live" and not src.startswith("rtsp://") and os.path.isfile(src)) else CLIP_FILE
    clip_path = os.path.join(UPLOAD_DATA_DIR, UPLOAD_OUTPUT_NAME) if active_mode == "upload" else live_clip
    if not os.path.isfile(clip_path):
        return jsonify({"error": "Clip not available yet."}), 404
    return send_file(clip_path, conditional=True)

@web_app.route("/image/<path:image_name>")
def serve_image(image_name):
    """Serve saved face crops, clothes crops, and full frames from the active data folder."""
    return send_from_directory(DATA_FOLDER, image_name)

def handle_shutdown_signal(signum, frame):
    """Stop live processing cleanly when SIGINT or SIGTERM arrives."""
    log_msg("info", f"Shutdown signal {signum} received; saving open visits.")
    stop_live_worker()
    raise SystemExit(0)

def start_server(mode="choose"):
    """Initialize server mode, install signal handlers, and run Flask cleanly."""
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGINT, handle_shutdown_signal)
        signal.signal(signal.SIGTERM, handle_shutdown_signal)
        if hasattr(signal, "SIGBREAK"):
            signal.signal(signal.SIGBREAK, handle_shutdown_signal)
    activate_mode(mode)
    print(f"Open http://{WEB_HOST}:{WEB_PORT} in your browser.")
    try:
        web_app.run(host=WEB_HOST, port=WEB_PORT, threaded=True)
    finally:
        stop_live_worker(); db.checkpoint_wal(DB_PATH); close_logger()

def get_cpu_model():
    """Return the CPU model string from Windows registry or platform.processor()."""
    if winreg is not None:
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        except OSError:
            pass
    return platform.processor() or "Unknown CPU"

def extract_opencv_build_lines():
    """Extract OpenCV threading and Video I/O lines from cv2.getBuildInformation()."""
    selected, in_video = [], False
    for line in cv2.getBuildInformation().splitlines():
        if "Video I/O:" in line:
            in_video = True
        elif in_video and line and not line.startswith("    "):
            in_video = False
        if in_video or "Parallel framework:" in line:
            selected.append(line)
    return selected

def print_profile_env():
    """Print CPU model, clock speed, core count, cv2.getNumThreads(), and OpenCV build lines."""
    import psutil
    freq = psutil.cpu_freq()
    freq_s = f"{freq.current:.0f}/{freq.max:.0f} MHz" if freq else "unknown"
    print(f"CPU: {get_cpu_model()} | Clock: {freq_s} | Cores: {os.cpu_count()} | cv2.getNumThreads(): {cv2.getNumThreads()}")
    for line in extract_opencv_build_lines():
        print(line)

def run_profile_loop(capture, fps, detector, recognizer, state, preview=False):
    """Run full live-equivalent per-frame pipeline over capture and time each stage."""
    video_frames, analysed_frames, last_merge, last_pv_t = 0, 0, 0.0, -1.0
    while True:
        t0 = time.perf_counter()
        read_ok, frame = capture.read()
        prof_add("decode", time.perf_counter() - t0)
        if not read_ok:
            break
        video_frames += 1; clip_s = video_frames / fps
        if (video_frames - 1) % ANALYSE_EVERY_N_FRAMES == 0:
            analysed_frames += 1
            step_frame_pipeline(frame, clip_s, detector, recognizer, state, draw=False, save_appearances=True)
            last_merge = run_periodic_merge(clip_s, last_merge, state["unknown"], state["clothes"], state["tracks"], (state["last_seen"], state["appear_seen"]))
        last_pv_t, _ = render_preview_if_due(frame, state["tracks"], 0.0, clip_s, last_pv_t, preview)
    return video_frames, analysed_frames

def print_profile_extras(an_n, vid_s):
    """Print fingerprint call breakdown and SQLite connection/commit counts."""
    vc, rc = _prof["fp_vote_calls"], _prof["fp_reverify_calls"]
    cc, ec = _prof["fp_clothes_calls"], _prof["fp_enrol_calls"]
    sface_n, sface_s = vc + rc, _prof["fp_vote_s"] + _prof["fp_reverify_s"]
    print(f"Fingerprints: {sface_n / an_n:.2f} SFace calls/af ({sface_n} total, {sface_s * MS_PER_SECOND / max(sface_n, 1):.2f} ms/call)")
    print(f"  first_vote: {vc} ({_prof['fp_vote_s'] * MS_PER_SECOND:.1f} ms) | reverify: {rc} ({_prof['fp_reverify_s'] * MS_PER_SECOND:.1f} ms) | clothes: {cc} ({_prof['fp_clothes_s'] * MS_PER_SECOND:.1f} ms) | enrolment: {ec} ({_prof['fp_enrol_s'] * MS_PER_SECOND:.1f} ms)")
    conns, commits = _prof["db_conns"], _prof["db_commits"]
    print(f"Database: {conns / an_n:.2f} conns/af ({conns / vid_s:.2f}/s, {conns} total) | {commits / an_n:.2f} commits/af ({commits / vid_s:.2f}/s, {commits} total)")

def print_profile_report(clip_path, video_frames, analysed_frames, fps, wall_s):
    """Print average ms per analysed frame and per second of video for every stage."""
    vid_s, an_n = max(video_frames / max(fps, 1.0), 1e-6), max(analysed_frames, 1)
    print(f"\nProfile: {clip_path} | {video_frames} frames @ {fps:.2f} FPS ({vid_s:.2f}s) | {analysed_frames} analysed (every {ANALYSE_EVERY_N_FRAMES})")
    print(f"{'Stage':<14} | {'ms / analysed frame':>19} | {'ms / s of video':>15}")
    print("-" * 55)
    for stage in ("decode", "motion", "detect", "track", "fingerprint", "clothes", "draw", "JPEG", "database"):
        ms = _prof[stage] * MS_PER_SECOND
        print(f"{stage:<14} | {ms / an_n:>19.2f} | {ms / vid_s:>15.2f}")
    stage_ms, wall_ms_s = sum(_prof[k] for k in ("decode", "motion", "detect", "track", "fingerprint", "clothes", "draw", "JPEG", "database")) * MS_PER_SECOND, wall_s * MS_PER_SECOND / vid_s
    print("-" * 55)
    print(f"{'Total (stages)':<14} | {stage_ms / an_n:>19.2f} | {stage_ms / vid_s:>15.2f}")
    print(f"{'Total wall CPU':<14} | {wall_s * MS_PER_SECOND / an_n:>19.2f} | {wall_ms_s:>15.2f} ({MS_PER_SECOND / max(wall_ms_s, 1e-6):.2f}x real-time)")
    print_profile_extras(an_n, vid_s)

def run_profile(clip_name=None, preview=False):
    """Profile one clip across all 9 R0 stages in a clean temporary directory."""
    global _prof
    target = clip_name or CLIP_FILE
    orig_dir, temp_dir = DATA_FOLDER, tempfile.mkdtemp()
    _prof = new_profile_stats()
    try:
        set_active_data_dir(temp_dir); ensure_data_folders(); db.init_db(DB_PATH)
        detector, recognizer = faces.load_models(DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH, DETECT_SCORE, DNN_THREADS)
        state = {"known": sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer), "unknown": [], "clothes": [], "last_seen": {}, "appear_seen": {}, "tracks": [], "every_n": ANALYSE_EVERY_N_FRAMES}
        cap = open_video(target); fps = valid_video_fps(cap)
        t_start = time.perf_counter()
        video_frames, analysed_frames = run_profile_loop(cap, fps, detector, recognizer, state, preview)
        wall_s = time.perf_counter() - t_start; cap.release()
        print_profile_env(); print_profile_report(target, video_frames, analysed_frames, fps, wall_s)
    finally:
        _prof = None; set_active_data_dir(orig_dir); shutil.rmtree(temp_dir)

def parse_profile_clip(argv):
    """Return clip path/name from --profile [--clip <name>] or --profile <name>."""
    if "--clip" in argv and len(argv) > argv.index("--clip") + 1:
        return argv[argv.index("--clip") + 1]
    idx = argv.index("--profile")
    return argv[idx + 1] if len(argv) > idx + 1 and not argv[idx + 1].startswith("--") else None

def parse_known_arg(argv):
    """Override KNOWN_FOLDER and health interval when --known or --health-every is passed."""
    global KNOWN_FOLDER, health_every_override
    if "--known" in argv and len(argv) > argv.index("--known") + 1:
        KNOWN_FOLDER = argv[argv.index("--known") + 1]
    if "--health-every" in argv and len(argv) > argv.index("--health-every") + 1:
        health_every_override = float(argv[argv.index("--health-every") + 1])

if __name__ == "__main__":
    parse_known_arg(sys.argv)
    if "--reset" in sys.argv:
        for folder in (LIVE_DATA_DIR, UPLOAD_DATA_DIR):
            set_active_data_dir(folder); db.reset_all(DB_PATH, DATA_FOLDER); ensure_data_folders()
        print("Cleared data/ and data_upload/ and reset databases. known/ was kept.")
    elif "--measure" in sys.argv:
        run_measure(*parse_measure_args(sys.argv))
    elif "--profile" in sys.argv:
        run_profile(parse_profile_clip(sys.argv), "--preview" in sys.argv)
    elif "--review" in sys.argv:
        clip, _, _, confirm_n = parse_measure_args(sys.argv)
        run_review(clip, confirm_n)
    elif "--help" in sys.argv or "-h" in sys.argv:
        print("Usage: python app.py [--live | --upload | --reset | --measure [--clip <clip>] | --profile [--clip <clip>] | --review [--clip <clip>]] [--known <folder>]")
    elif "--live" in sys.argv:
        start_server("live")
    elif "--upload" in sys.argv:
        start_server("upload")
    else:
        start_server("choose")