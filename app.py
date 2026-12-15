import os
import shutil
import sys
import tempfile
import threading
import time
import traceback

# Force TCP transport so RTSP frames do not drop or pixelate over UDP.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import numpy as np
from flask import Flask, Response, jsonify, send_file, send_from_directory
import db
import faces

# --- Video ---
VIDEO_SOURCE = "rtsp://localhost:8554/cam1"
CLIP_FILE = "test.mp4"
KNOWN_FOLDER = "known"
DATA_FOLDER = "data"
DB_PATH = os.path.join(DATA_FOLDER, "app.db")
FACES_FOLDER = os.path.join(DATA_FOLDER, "faces")
FRAMES_FOLDER = os.path.join(DATA_FOLDER, "frames")
DEFAULT_CLIP_FPS = 30.0
MIN_CLIP_DURATION_SECONDS = 1.0
FPS_REPORT_SECONDS = 1.0
READ_WAIT_SECONDS = 0.005

# --- Faces ---
DETECTOR_MODEL_PATH = os.path.join("models", "face_detection_yunet_2026may.onnx")
RECOGNIZER_MODEL_PATH = os.path.join("models", "face_recognition_sface_2021dec.onnx")
DETECT_SCORE = 0.85
MIN_FACE_PIXELS = 40
GOOD_DETECT_SCORE = 0.9
GOOD_FACE_PIXELS = 60
GOOD_NOSE_OFFSET_RATIO = 0.25
MATCH_THRESHOLD = 0.45
# Best Known person must beat the second-best different person by this margin.
MATCH_MARGIN = 0.05

# --- Tracking ---
TRACK_IOU_MIN = 0.3
TRACK_MAX_MISSED = 5
VOTES_NEEDED = 3
NEW_APPEARANCE_GAP_SECONDS = 5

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
CLIP_SEQUENCES = {
    "test.mp4": (
        os.path.join("D:\\chokepoint", "P2E_S3_C1"),
        [os.path.join("D:\\chokepoint", "orig", "P2E_S3_C1.1"), os.path.join("D:\\chokepoint", "orig", "P2E_S3_C1.2")],
    ),
    "test2.mp4": (
        os.path.join("D:\\chokepoint", "P2E_S4_C1"),
        [os.path.join("D:\\chokepoint", "orig", "P2E_S4_C1.1"), os.path.join("D:\\chokepoint", "orig", "P2E_S4_C1.2")],
    ),
    "test_crowd.mp4": (
        os.path.join("D:\\chokepoint", "P2E_S5_C1"),
        [os.path.join("D:\\chokepoint", "orig", "P2E_S5_C1.1")],
    ),
}
MEASURE_FPS = 30.0
EXPECTED_KNOWN_COUNT = 15
PERCENTILE_LOW = 10
PERCENTILE_MID = 50
PERCENTILE_HIGH = 90

web_app = Flask(__name__)
frame_lock = threading.Lock()
latest_jpeg_bytes = None
raw_frame_lock = threading.Lock()
latest_raw_frame = None
stream_ended = False

def ensure_data_folders():
    """Create data/faces and data/frames folders if they do not exist yet."""
    os.makedirs(FACES_FOLDER, exist_ok=True)
    os.makedirs(FRAMES_FOLDER, exist_ok=True)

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

def open_video(source):
    """Open the video file or RTSP stream, or stop with a clear message if it fails."""
    capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG) if source.startswith("rtsp://") else cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"Error: could not open video source '{source}'.")
        print("Start MediaMTX and ffmpeg first." if source.startswith("rtsp://") else f"Make sure {CLIP_FILE} is present.")
        raise SystemExit(1)
    return capture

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
            samples.append((image, found_faces[0], faces.make_fingerprint(recognizer, image, found_faces[0])))
    if not samples:
        return
    person_id = db.add_person(DB_PATH, person_name, "known", "")
    crop_path = save_face_crop(samples[0][0], samples[0][1], person_id)
    db.update_person_crop(DB_PATH, person_id, crop_path)
    for _, _, fingerprint in samples:
        db.add_fingerprint(DB_PATH, person_id, fingerprint, source="face")

def sync_known_people_to_db(known_folder, detector, recognizer):
    """Store new known/ people into SQLite once and return all known face fingerprints."""
    if not os.path.isdir(known_folder):
        print(f"Error: '{known_folder}/' folder not found.")
        raise SystemExit(1)
    for person_name in sorted(os.listdir(known_folder)):
        person_dir = os.path.join(known_folder, person_name)
        if os.path.isdir(person_dir) and db.get_person_by_name(DB_PATH, person_name) is None:
            enroll_known_person(person_name, person_dir, detector, recognizer)
    known_people = db.load_fingerprints_by_kind(DB_PATH, "known", source="face")
    if not known_people:
        print(f"Error: '{known_folder}/' is empty or has no readable face photos.")
        raise SystemExit(1)
    print(f"Loaded {len(known_people)} known fingerprint(s) from database.")
    return known_people

def best_person_match(fingerprint, people_with_ids):
    """Find the closest (person_id, name, score) from [(id, name, vector), ...]."""
    best_id, best_name, best_score = None, None, 0.0
    for person_id, person_name, stored_fingerprint in people_with_ids:
        score = faces.cosine_score(fingerprint, stored_fingerprint)
        if score > best_score:
            best_id, best_name, best_score = person_id, person_name, score
    return best_id, best_name, best_score

def best_score_for_person(fingerprint, person_id, people_with_ids):
    """Return the highest cosine score for one specific person_id."""
    best_score = 0.0
    for existing_id, _, stored_fingerprint in people_with_ids:
        if existing_id == person_id:
            best_score = max(best_score, faces.cosine_score(fingerprint, stored_fingerprint))
    return best_score

def best_known_match(fingerprint, known_people):
    """Return (best_id, best_name, best_score, second_best_score) across distinct Known people."""
    scores_by_person, names_by_person = {}, {}
    for person_id, person_name, stored_fingerprint in known_people:
        names_by_person[person_id] = person_name
        score = faces.cosine_score(fingerprint, stored_fingerprint)
        if person_id not in scores_by_person or score > scores_by_person[person_id]:
            scores_by_person[person_id] = score
    ranked = sorted(scores_by_person.items(), key=get_second_item, reverse=True)
    if not ranked:
        return None, None, 0.0, 0.0
    best_id, best_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    return best_id, names_by_person[best_id], best_score, second_score

def get_second_item(pair):
    """Return the score element of a (person_id, score) pair for sorting."""
    return pair[1]

def count_person_fingerprints(person_id, people_with_ids):
    """Return how many stored fingerprints currently belong to person_id."""
    count = 0
    for existing_id, _, _ in people_with_ids:
        if existing_id == person_id:
            count = count + 1
    return count

def maybe_add_unknown_fingerprint(person_id, person_name, fingerprint, score, unknown_people):
    """Save a new-look face fingerprint (below NEW_LOOK_BELOW) for an Unknown up to the limit."""
    if score < NEW_LOOK_BELOW and count_person_fingerprints(person_id, unknown_people) < MAX_UNKNOWN_FINGERPRINTS:
        db.add_fingerprint(DB_PATH, person_id, fingerprint, source="face")
        unknown_people.append((person_id, person_name, fingerprint))

def maybe_add_clothes_fingerprint(person_id, person_name, clothes_vector, unknown_clothes):
    """Save a clothes fingerprint for an Unknown person up to MAX_CLOTHES_FINGERPRINTS."""
    if clothes_vector is None:
        return
    if count_person_fingerprints(person_id, unknown_clothes) < MAX_CLOTHES_FINGERPRINTS:
        db.add_fingerprint(DB_PATH, person_id, clothes_vector, source="clothes")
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
    person_name = f"Unknown {db.next_unknown_number(DB_PATH)}"
    person_id = db.add_person(DB_PATH, person_name, "unknown", "")
    db.update_person_crop(DB_PATH, person_id, save_face_crop(frame, face, person_id))
    db.add_fingerprint(DB_PATH, person_id, fingerprint, source="face")
    unknown_people.append((person_id, person_name, fingerprint))
    maybe_add_clothes_fingerprint(person_id, person_name, clothes_vector, unknown_clothes)
    print(f"New person saved: {person_name}")
    return person_id, person_name

def maybe_save_appearance(frame, person_id, person_name, clip_seconds, last_seen_seconds):
    """Record a new appearance if this person has been away longer than the gap."""
    previous_seconds = last_seen_seconds.get(person_id)
    if previous_seconds is None or abs(clip_seconds - previous_seconds) > NEW_APPEARANCE_GAP_SECONDS:
        frame_path = save_full_frame(frame, person_id, clip_seconds)
        db.add_appearance(DB_PATH, person_id, clip_seconds, frame_path)
        print(f"Saved appearance: {person_name} at {clip_seconds:.1f}s")
    last_seen_seconds[person_id] = clip_seconds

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
        "box": face_box,
        "missed_frames": 0,
        "fingerprints": [],
        "clothes_fingerprints": [],
        "person_id": None,
        "person_name": None,
        "is_known": False,
        "score": 0.0,
    }

def match_or_create_track(face, tracks, matched_indices):
    """Match a detected face to the highest-IoU track or start a new track."""
    face_box = [float(face[0]), float(face[1]), float(face[2]), float(face[3])]
    best_index, best_iou = None, 0.0
    for index, track in enumerate(tracks):
        if index in matched_indices:
            continue
        iou = box_iou(face_box, track["box"])
        if iou >= TRACK_IOU_MIN and iou > best_iou:
            best_index, best_iou = index, iou
    if best_index is not None:
        tracks[best_index]["box"] = face_box
        tracks[best_index]["missed_frames"] = 0
        matched_indices.add(best_index)
        return tracks[best_index]
    tracks.append(new_track(face_box))
    matched_indices.add(len(tracks) - 1)
    return tracks[-1]

def prune_missed_tracks(tracks, matched_indices):
    """Increment missed counts on unmatched tracks and drop tracks missing too long."""
    kept_tracks = []
    for index, track in enumerate(tracks):
        if index not in matched_indices:
            track["missed_frames"] = track["missed_frames"] + 1
        if track["missed_frames"] <= TRACK_MAX_MISSED:
            kept_tracks.append(track)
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
        clothes_id, clothes_name, _ = match_unknown_by_clothes(averaged_face, averaged_clothes, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds)
        if clothes_id is not None:
            face_score = best_score_for_person(averaged_face, clothes_id, unknown_people)
            maybe_add_unknown_fingerprint(clothes_id, clothes_name, averaged_face, face_score, unknown_people)
            maybe_add_clothes_fingerprint(clothes_id, clothes_name, averaged_clothes, unknown_clothes)
            return clothes_id, clothes_name, face_score
    return None, None, score

def decide_track_identity(frame, face, averaged_face, averaged_clothes, known_people, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes):
    """Decide Known (face only), existing Unknown (face or clothes), or new Unknown once."""
    person_id, person_name, score, second_score = best_known_match(averaged_face, known_people)
    if person_id is not None and score >= MATCH_THRESHOLD and (score - second_score) >= MATCH_MARGIN:
        return person_id, person_name, score, True
    joined_id, joined_name, joined_score = join_existing_unknown(averaged_face, averaged_clothes, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes)
    if joined_id is not None:
        return joined_id, joined_name, joined_score, False
    new_id, new_name = record_new_unknown(frame, face, averaged_face, averaged_clothes if use_clothes else None, unknown_people, unknown_clothes)
    return new_id, new_name, joined_score, False

def collect_track_votes(frame, face, track, recognizer, use_clothes):
    """Append one good-face fingerprint (and optional clothes histogram) to track."""
    track["fingerprints"].append(faces.make_fingerprint(recognizer, frame, face))
    if use_clothes and len(track["clothes_fingerprints"]) < MAX_CLOTHES_FINGERPRINTS:
        clothes_vector = faces.clothes_fingerprint(frame, face, MIN_TORSO_PIXELS)
        if clothes_vector is not None:
            track["clothes_fingerprints"].append(clothes_vector)

def process_tracked_face(frame, face, track, recognizer, known_people, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes):
    """Collect good-face votes until decided, then keep the track identity for life."""
    if not faces.is_good_face(face, GOOD_DETECT_SCORE, GOOD_FACE_PIXELS, GOOD_NOSE_OFFSET_RATIO):
        return None, "...", GREY_COLOR
    if track["person_id"] is None:
        collect_track_votes(frame, face, track, recognizer, use_clothes)
        if len(track["fingerprints"]) < VOTES_NEEDED:
            return None, "Analysing", GREY_COLOR
        averaged_face = faces.average_fingerprints(track["fingerprints"])
        averaged_clothes = faces.average_fingerprints(track["clothes_fingerprints"]) if use_clothes and track["clothes_fingerprints"] else None
        pid, pname, score, is_known = decide_track_identity(frame, face, averaged_face, averaged_clothes, known_people, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, use_clothes)
        track["person_id"], track["person_name"], track["is_known"], track["score"] = pid, pname, is_known, score
    if not track["is_known"]:
        unknown_last_seen[track["person_id"]] = clip_seconds
    if track["is_known"]:
        return track["person_id"], f"{track['person_name']} ({track['score']:.2f})", KNOWN_COLOR
    return track["person_id"], track["person_name"], UNKNOWN_COLOR

def handle_frame(frame, detector, recognizer, known_people, unknown_people, unknown_clothes, unknown_last_seen, last_seen_seconds, tracks, clip_seconds):
    """Detect faces, track them across frames, and record appearances once decided."""
    matched_indices = set()
    for face in faces.detect_faces(detector, frame, MIN_FACE_PIXELS):
        if DRAW_TORSO_BOX:
            draw_torso_debug_box(frame, face)
        track = match_or_create_track(face, tracks, matched_indices)
        decided_id, label_text, box_color = process_tracked_face(frame, face, track, recognizer, known_people, unknown_people, unknown_clothes, unknown_last_seen, clip_seconds, USE_CLOTHES)
        if decided_id is not None:
            maybe_save_appearance(frame, decided_id, track["person_name"], clip_seconds, last_seen_seconds)
        draw_face_label(frame, face, label_text, box_color)
    prune_missed_tracks(tracks, matched_indices)

def load_groundtruth_single_faces(groundtruth_folder):
    """Return {frame_number_str: real_person_id} for ChokePoint frames with one person."""
    if not os.path.isdir(groundtruth_folder):
        print(f"Error: ChokePoint ground-truth folder not found at '{groundtruth_folder}'.")
        raise SystemExit(1)
    frame_to_people = {}
    for real_id in sorted(os.listdir(groundtruth_folder)):
        person_dir = os.path.join(groundtruth_folder, real_id)
        if not os.path.isdir(person_dir):
            continue
        for filename in os.listdir(person_dir):
            if filename.lower().endswith((".pgm", ".jpg", ".jpeg", ".png")):
                frame_to_people.setdefault(os.path.splitext(filename)[0], []).append(real_id)
    # Only single-person frames give an unambiguous ground-truth label per face.
    return {stem: ids[0] for stem, ids in frame_to_people.items() if len(ids) == 1}

def evaluate_measure_frame(frame, real_id, frame_index, detector, recognizer, known_people, unknown_people, unknown_clothes, unknown_last_seen, tracks, use_clothes):
    """Run S11 tracked matching on one ground-truth frame and return outcome tuple or None."""
    detected_faces = faces.detect_faces(detector, frame, MIN_FACE_PIXELS)
    # Skip frames with 0 or 2+ detections so we never pair the wrong face with real_id.
    if len(detected_faces) != 1:
        return None
    face = detected_faces[0]
    matched_indices = set()
    track = match_or_create_track(face, tracks, matched_indices)
    decided_id, _, _ = process_tracked_face(frame, face, track, recognizer, known_people, unknown_people, unknown_clothes, unknown_last_seen, frame_index / MEASURE_FPS, use_clothes)
    prune_missed_tracks(tracks, matched_indices)
    assigned_name = track["person_name"] if decided_id is not None else None
    fingerprint = faces.make_fingerprint(recognizer, frame, face) if decided_id is not None else None
    return real_id, assigned_name, track["is_known"], fingerprint

def iter_sequence_images(sequence_folders):
    """Yield (stem, image_path) in order across all ChokePoint sequence folders."""
    for folder in sequence_folders:
        if not os.path.isdir(folder):
            print(f"Error: ChokePoint sequence folder not found at '{folder}'.")
            raise SystemExit(1)
        for filename in sorted(os.listdir(folder)):
            if filename.lower().endswith((".jpg", ".jpeg", ".png")):
                yield os.path.splitext(filename)[0], os.path.join(folder, filename)

def collect_measure_samples(sequence_folders, groundtruth_by_frame, detector, recognizer, known_people, use_clothes):
    """Run tracked matching over ChokePoint frames and collect evaluation records."""
    unknown_people, unknown_clothes, unknown_last_seen, tracks = [], [], {}, []
    decided_samples, all_gt_outcomes = [], []
    for frame_index, (stem, path) in enumerate(iter_sequence_images(sequence_folders), start=1):
        real_id = groundtruth_by_frame.get(stem)
        frame = cv2.imread(path) if real_id is not None else None
        if frame is None:
            continue
        outcome = evaluate_measure_frame(frame, real_id, frame_index, detector, recognizer, known_people, unknown_people, unknown_clothes, unknown_last_seen, tracks, use_clothes)
        if outcome is not None:
            all_gt_outcomes.append((outcome[0], outcome[1], outcome[2]))
            if outcome[3] is not None:
                decided_samples.append((outcome[0], outcome[1], outcome[3]))
    return decided_samples, all_gt_outcomes

def print_score_group_stats(group_label, scores):
    """Print count, min, 10th percentile, median, 90th percentile, and max for scores."""
    if not scores:
        print(f"{group_label}: count=0")
        return
    values = np.array(scores, dtype=np.float32)
    print(f"{group_label}: count={len(values)} | min={float(np.min(values)):.4f} | p10={float(np.percentile(values, PERCENTILE_LOW)):.4f} | median={float(np.percentile(values, PERCENTILE_MID)):.4f} | p90={float(np.percentile(values, PERCENTILE_HIGH)):.4f} | max={float(np.max(values)):.4f}")

def summarize_cosine_scores(samples):
    """Compute pairwise cosine scores for same-person and different-person frame pairs."""
    same_scores, diff_scores, total = [], [], len(samples)
    for index_a in range(total):
        real_a, _, vector_a = samples[index_a]
        for index_b in range(index_a + 1, total):
            real_b, _, vector_b = samples[index_b]
            score = faces.cosine_score(vector_a, vector_b)
            (same_scores if real_a == real_b else diff_scores).append(score)
    print_score_group_stats("SAME real person", same_scores)
    print_score_group_stats("DIFFERENT real people", diff_scores)

def summarize_identity_cards(samples):
    """Count cards per real person and wrong merges across assigned identities."""
    real_to_ids, id_to_reals = {}, {}
    for real_id, assigned_name, _ in samples:
        real_to_ids.setdefault(real_id, set()).add(assigned_name)
        id_to_reals.setdefault(assigned_name, set()).add(real_id)
    num_real = len(real_to_ids)
    avg_cards = sum(len(c) for c in real_to_ids.values()) / num_real if num_real else 0.0
    wrong_merges = sum(1 for reals in id_to_reals.values() if len(reals) > 1)
    print(f"Real people: {num_real} | Identities (cards): {len(id_to_reals)} | Avg cards per real person: {avg_cards:.2f}")
    print(f"Wrong merges (identities with >1 real person): {wrong_merges}")

def summarize_known_recall(all_gt_outcomes, known_people):
    """Print Known recall and stranger false positives across all evaluated GT faces."""
    enrolled = {name for _, name, _ in known_people}
    known_total = sum(1 for real_id, _, _ in all_gt_outcomes if real_id in enrolled)
    known_ok = sum(1 for real_id, name, _ in all_gt_outcomes if real_id in enrolled and name == real_id)
    stranger_total = len(all_gt_outcomes) - known_total
    stranger_fp = sum(1 for real_id, _, is_known in all_gt_outcomes if real_id not in enrolled and is_known)
    known_pct = (100.0 * known_ok / known_total) if known_total else 0.0
    print(f"Known recall: {known_ok}/{known_total} ({known_pct:.1f}%) | Stranger false positives: {stranger_fp}/{stranger_total}")

def check_known_people_db(db_path):
    """Verify the main database holds exactly 15 Known people with no duplicate names."""
    if not os.path.exists(db_path):
        print(f"Known DB check: database not found at '{db_path}'. Run python app.py once first.")
        return
    known_names = [row[1] for row in db.list_people(db_path, include_empty=True) if row[2] == "known"]
    status = "PASS" if len(known_names) == EXPECTED_KNOWN_COUNT and len(set(known_names)) == EXPECTED_KNOWN_COUNT else "FAIL"
    print(f"Known DB check [{status}]: {len(known_names)} known row(s), {len(set(known_names))} unique name(s) (expected {EXPECTED_KNOWN_COUNT}).")

def measure_one_mode(detector, recognizer, sequence_folders, groundtruth_by_frame, use_clothes):
    """Run --measure in a clean temporary DB so data/app.db is never modified."""
    global DB_PATH, FACES_FOLDER, FRAMES_FOLDER
    print(f"\n=== Measuring with USE_CLOTHES = {use_clothes} ===")
    temp_dir = tempfile.mkdtemp()
    orig_paths = (DB_PATH, FACES_FOLDER, FRAMES_FOLDER)
    try:
        DB_PATH, FACES_FOLDER, FRAMES_FOLDER = os.path.join(temp_dir, "measure.db"), os.path.join(temp_dir, "faces"), os.path.join(temp_dir, "frames")
        ensure_data_folders()
        db.init_db(DB_PATH)
        known_people = sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer)
        decided, outcomes = collect_measure_samples(sequence_folders, groundtruth_by_frame, detector, recognizer, known_people, use_clothes)
    finally:
        DB_PATH, FACES_FOLDER, FRAMES_FOLDER = orig_paths
        shutil.rmtree(temp_dir)
    print(f"Evaluated {len(outcomes)} single-person ground-truth face(s) ({len(decided)} decided).")
    summarize_known_recall(outcomes, known_people)
    summarize_cosine_scores(decided)
    summarize_identity_cards(decided)

def run_measure(clip_name=None):
    """Run --measure on the chosen CLIP_FILE (or command-line clip name) with frozen constants."""
    target_clip = clip_name or CLIP_FILE
    if target_clip not in CLIP_SEQUENCES:
        print(f"Error: no ChokePoint sequence mapping for '{target_clip}' in CLIP_SEQUENCES.")
        raise SystemExit(1)
    groundtruth_folder, sequence_folders = CLIP_SEQUENCES[target_clip]
    print(f"Clip selected: {target_clip}")
    check_known_people_db(DB_PATH)
    detector, recognizer = faces.load_models(DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH, DETECT_SCORE)
    groundtruth_by_frame = load_groundtruth_single_faces(groundtruth_folder)
    measure_one_mode(detector, recognizer, sequence_folders, groundtruth_by_frame, USE_CLOTHES)

def update_latest_jpeg(frame):
    """Encode frame as JPEG bytes for the /live web stream."""
    global latest_jpeg_bytes
    encoded_ok, jpeg_buffer = cv2.imencode(".jpg", frame)
    if not encoded_ok:
        return
    with frame_lock:
        latest_jpeg_bytes = jpeg_buffer.tobytes()

def read_frames_loop(capture, is_rtsp):
    """Continuously drain the camera/RTSP buffer so frames never pixelate or lag."""
    global latest_raw_frame, stream_ended
    while True:
        read_ok, frame = capture.read()
        if not read_ok:
            if is_rtsp:
                print("RTSP stream ended or disconnected. Check MediaMTX and ffmpeg.")
                stream_ended = True
                break
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        with raw_frame_lock:
            latest_raw_frame = frame

def next_raw_frame():
    """Return a copy of the latest captured frame, or None if not ready yet."""
    with raw_frame_lock:
        return None if latest_raw_frame is None else latest_raw_frame.copy()

def report_fps(fps_frame_count, window_start_time, frames_per_second):
    """Update and print frames per second once per FPS_REPORT_SECONDS window."""
    elapsed = time.time() - window_start_time
    if elapsed >= FPS_REPORT_SECONDS:
        frames_per_second = fps_frame_count / elapsed
        print(f"FPS: {frames_per_second:.1f}")
        return 0, time.time(), frames_per_second
    return fps_frame_count, window_start_time, frames_per_second

def setup_video_state(source):
    """Load models, database fingerprints, and start the background frame reader."""
    global latest_raw_frame, stream_ended
    stream_ended, latest_raw_frame = False, None
    ensure_data_folders()
    db.init_db(DB_PATH)
    detector, recognizer = faces.load_models(DETECTOR_MODEL_PATH, RECOGNIZER_MODEL_PATH, DETECT_SCORE)
    known_people = sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer)
    unknown_people = db.load_fingerprints_by_kind(DB_PATH, "unknown", source="face")
    unknown_clothes = db.load_fingerprints_by_kind(DB_PATH, "unknown", source="clothes")
    is_rtsp = source.startswith("rtsp://")
    clip_duration = get_clip_duration(CLIP_FILE) if is_rtsp else 0.0
    threading.Thread(target=read_frames_loop, args=(open_video(source), is_rtsp), daemon=True).start()
    return detector, recognizer, known_people, unknown_people, unknown_clothes, is_rtsp, clip_duration

def run_video_thread(source):
    """Run video_loop and print a full traceback if an unexpected error occurs."""
    try:
        video_loop(source)
    except Exception:
        traceback.print_exc()

def video_loop(source):
    """Run face recognition in the background and update the latest JPEG frame."""
    detector, recognizer, known_people, unknown_people, unknown_clothes, is_rtsp, clip_duration = setup_video_state(source)
    stream_start, last_seen, unknown_seen, tracks = time.time(), {}, {}, []
    fps_count, window_start, fps = 0, time.time(), 0.0
    while not stream_ended:
        frame = next_raw_frame()
        if frame is None:
            time.sleep(READ_WAIT_SECONDS)
            continue
        clip_seconds = (time.time() - stream_start) % max(clip_duration, 1.0) if is_rtsp else (time.time() - stream_start)
        handle_frame(frame, detector, recognizer, known_people, unknown_people, unknown_clothes, unknown_seen, last_seen, tracks, clip_seconds)
        fps_count, window_start, fps = report_fps(fps_count + 1, window_start, fps)
        draw_fps(frame, fps)
        update_latest_jpeg(frame)

def generate_live_frames():
    """Yield multipart JPEG frames continuously for the browser <img> tag."""
    while True:
        with frame_lock:
            jpeg = latest_jpeg_bytes
        if jpeg is not None:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        time.sleep(STREAM_SLEEP_SECONDS)

@web_app.route("/")
def home_page():
    """Serve the single-page web interface."""
    return send_file("index.html")

@web_app.route("/live")
def live_stream():
    """Stream annotated live frames as Motion JPEG."""
    return Response(generate_live_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")

@web_app.route("/api/people")
def api_people():
    """Return every saved person and their appearance count as JSON."""
    rows = db.list_people(DB_PATH)
    return jsonify([{"id": pid, "name": name, "kind": kind, "crop_path": crop, "appearances": apps} for pid, name, kind, crop, apps in rows])

@web_app.route("/api/people/<int:person_id>")
def api_person_detail(person_id):
    """Return one person and all of their recorded appearances as JSON."""
    person_row = next((row for row in db.list_people(DB_PATH) if row[0] == person_id), None)
    if person_row is None:
        return jsonify({"error": "Person not found"}), 404
    apps = [{"id": aid, "clip_seconds": sec, "frame_path": fp} for aid, sec, fp in db.list_appearances(DB_PATH, person_id)]
    return jsonify({"id": person_row[0], "name": person_row[1], "kind": person_row[2], "crop_path": person_row[3], "appearances": apps})

@web_app.route("/clip")
def serve_clip():
    """Serve the test video file with range support so seeking works in browsers."""
    return send_file(CLIP_FILE, conditional=True)

@web_app.route("/image/<path:image_name>")
def serve_image(image_name):
    """Serve saved face crops and full frames from data/."""
    return send_from_directory(DATA_FOLDER, image_name)

if __name__ == "__main__":
    if "--reset" in sys.argv:
        db.reset_all(DB_PATH, DATA_FOLDER)
        ensure_data_folders()
        print("Cleared data/ and reset the database. known/ was kept.")
    elif "--measure" in sys.argv:
        idx = sys.argv.index("--measure")
        run_measure(sys.argv[idx + 1] if len(sys.argv) > idx + 1 else None)
    else:
        db.init_db(DB_PATH)
        ensure_data_folders()
        threading.Thread(target=run_video_thread, args=(VIDEO_SOURCE,), daemon=True).start()
        print(f"Open http://{WEB_HOST}:{WEB_PORT} in your browser.")
        web_app.run(host=WEB_HOST, port=WEB_PORT, threaded=True)