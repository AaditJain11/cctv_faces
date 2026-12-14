import os
import shutil
import sys
import tempfile
import threading
import time

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
import numpy as np
from flask import Flask, Response, jsonify, send_file, send_from_directory
import db
import faces

VIDEO_SOURCE = "rtsp://localhost:8554/cam1"

CLIP_FILE = "test.mp4"

KNOWN_FOLDER = "known"

DATA_FOLDER = "data"

DB_PATH = os.path.join(DATA_FOLDER, "app.db")

FACES_FOLDER = os.path.join(DATA_FOLDER, "faces")

FRAMES_FOLDER = os.path.join(DATA_FOLDER, "frames")

DETECTOR_MODEL_PATH = os.path.join("models", "face_detection_yunet_2026may.onnx")

RECOGNIZER_MODEL_PATH = os.path.join("models", "face_recognition_sface_2021dec.onnx")

MATCH_THRESHOLD = 0.45

# Best Known person must also beat the second-best different person by this margin.
MATCH_MARGIN = 0.05

# Set near S10a same-person p10 (0.5003) and below Known 0.45, while well above different-person p90 (0.1908);
# the single different-person max (0.8067) out of 929,185 pairs is an outlier that would block ~90% of same-person matches.
UNKNOWN_MATCH_THRESHOLD = 0.42

# Each Unknown stores up to 5 varied looks (below 0.80 similarity) to merge across angles.
MAX_UNKNOWN_FINGERPRINTS = 5

NEW_LOOK_BELOW = 0.80

# Clothes cue constants: clothes never name Known people and only help join recent Unknowns.
USE_CLOTHES = True

DRAW_TORSO_BOX = False

TORSO_COLOR = (255, 0, 0)

MIN_TORSO_PIXELS = 20

MAX_CLOTHES_FINGERPRINTS = 5

UNKNOWN_WEAK_THRESHOLD = 0.30

CLOTHES_THRESHOLD = 0.90

CLOTHES_MEMORY_SECONDS = 120

# Quality gate constants so blurry, tiny, or sideways faces never create or match identities.
GOOD_DETECT_SCORE = 0.9

GOOD_FACE_PIXELS = 60

GOOD_NOSE_OFFSET_RATIO = 0.25

# IoU tracking constants to follow the same face across analysed frames before voting.
TRACK_IOU_MIN = 0.3

TRACK_MAX_MISSED = 5

VOTES_NEEDED = 3

DETECT_SCORE = 0.85

MIN_FACE_PIXELS = 40

NEW_APPEARANCE_GAP_SECONDS = 5

JUMP_BACK_SECONDS = 3

FPS_REPORT_SECONDS = 1.0

WEB_HOST = "127.0.0.1"

WEB_PORT = 5000

STREAM_SLEEP_SECONDS = 0.03

KNOWN_COLOR = (0, 255, 0)

UNKNOWN_COLOR = (0, 0, 255)

# Grey box colour for faces that fail the quality gate or are still collecting votes.
GREY_COLOR = (128, 128, 128)

FPS_TEXT_COLOR = (0, 255, 0)

# Maps each CLIP_FILE choice to its ChokePoint ground-truth and sequence folders for --measure.
CLIP_SEQUENCES = {
    "test.mp4": (
        os.path.join("D:\\chokepoint", "P2E_S3_C1"),
        [
            os.path.join("D:\\chokepoint", "orig", "P2E_S3_C1.1"),
            os.path.join("D:\\chokepoint", "orig", "P2E_S3_C1.2"),
        ],
    ),
    "test2.mp4": (
        os.path.join("D:\\chokepoint", "P2E_S4_C1"),
        [
            os.path.join("D:\\chokepoint", "orig", "P2E_S4_C1.1"),
            os.path.join("D:\\chokepoint", "orig", "P2E_S4_C1.2"),
        ],
    ),
    "test_crowd.mp4": (
        os.path.join("D:\\chokepoint", "P2E_S5_C1"),
        [
            os.path.join("D:\\chokepoint", "orig", "P2E_S5_C1.1"),
            os.path.join("D:\\chokepoint", "orig", "P2E_S5_C1.2"),
        ],
    ),
}

# ChokePoint sequences run at 30 fps, matching test.mp4 timing during --measure.
MEASURE_FPS = 30.0

# Portal 2 evaluation expects exactly 15 enrolled Known people in SQLite.
EXPECTED_KNOWN_COUNT = 15

# Percentiles reported for same-person and different-person cosine score distributions.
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
    clip_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    capture.release()
    return max(frame_count / clip_fps, 1.0)

def open_video(source):
    """Open the video file or RTSP stream, or stop with a clear message if it fails."""
    capture = cv2.VideoCapture(source, cv2.CAP_FFMPEG) if source.startswith("rtsp://") else cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"Error: could not open video source '{source}'.")
        if source.startswith("rtsp://"):
            print("Start MediaMTX (mediamtx.exe) and the ffmpeg RTSP publisher first.")
        else:
            print("Make sure test.mp4 is inside your project folder.")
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

def sync_known_people_to_db(known_folder, detector, recognizer):
    """Store new known/ people into SQLite once and return all known face fingerprints."""
    if not os.path.isdir(known_folder):
        print(f"Error: '{known_folder}/' folder not found.")
        raise SystemExit(1)

    for person_name in sorted(os.listdir(known_folder)):
        person_dir = os.path.join(known_folder, person_name)
        if not os.path.isdir(person_dir):
            continue
        if db.get_person_by_name(DB_PATH, person_name) is not None:
            continue

        saved_samples = []
        for filename in sorted(os.listdir(person_dir)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            image = cv2.imread(os.path.join(person_dir, filename))
            if image is None:
                continue
            found_faces = faces.detect_faces(detector, image, MIN_FACE_PIXELS)
            if not found_faces:
                continue
            fingerprint = faces.make_fingerprint(recognizer, image, found_faces[0])
            saved_samples.append((image, found_faces[0], fingerprint))

        if saved_samples:
            person_id = db.add_person(DB_PATH, person_name, "known", "")
            first_image, first_face, _ = saved_samples[0]
            crop_path = save_face_crop(first_image, first_face, person_id)
            db.update_person_crop(DB_PATH, person_id, crop_path)
            for _, _, fingerprint in saved_samples:
                db.add_fingerprint(DB_PATH, person_id, fingerprint, source="face")

    known_people = db.load_fingerprints_by_kind(DB_PATH, "known", source="face")
    if not known_people:
        print(f"Error: '{known_folder}/' is empty or has no readable face photos.")
        print("Add folders like known/Asha/1.jpg with clear face photos first.")
        raise SystemExit(1)

    print(f"Loaded {len(known_people)} known fingerprint(s) from database.")
    return known_people

def best_person_match(fingerprint, people_with_ids):
    """Find the closest (person_id, name, score) from [(id, name, vector), ...]."""
    best_id = None
    best_name = None
    best_score = 0.0

    for person_id, person_name, stored_fingerprint in people_with_ids:
        score = faces.cosine_score(fingerprint, stored_fingerprint)
        if score > best_score:
            best_score = score
            best_id = person_id
            best_name = person_name

    return best_id, best_name, best_score

def best_score_for_person(fingerprint, person_id, people_with_ids):
    """Return the highest cosine score for one specific person_id."""
    best_score = 0.0
    for existing_id, _, stored_fingerprint in people_with_ids:
        if existing_id == person_id:
            score = faces.cosine_score(fingerprint, stored_fingerprint)
            if score > best_score:
                best_score = score
    return best_score

def best_known_match(fingerprint, known_people):
    """Return (best_id, best_name, best_score, second_best_score) across distinct Known people."""
    scores_by_person = {}
    names_by_person = {}
    for person_id, person_name, stored_fingerprint in known_people:
        score = faces.cosine_score(fingerprint, stored_fingerprint)
        names_by_person[person_id] = person_name
        if person_id not in scores_by_person or score > scores_by_person[person_id]:
            scores_by_person[person_id] = score

    best_id = None
    best_score = 0.0
    second_best_score = 0.0
    for person_id, person_score in scores_by_person.items():
        if person_score > best_score:
            second_best_score = best_score
            best_score = person_score
            best_id = person_id
        elif person_score > second_best_score:
            second_best_score = person_score

    best_name = names_by_person.get(best_id)
    return best_id, best_name, best_score, second_best_score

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

def match_unknown_by_clothes(
    averaged_face,
    averaged_clothes,
    unknown_people,
    unknown_clothes,
    unknown_last_seen,
    clip_seconds,
):
    """Join a recently seen Unknown using weak face similarity plus strong clothes match."""
    if averaged_clothes is None:
        return None, None, 0.0

    best_id = None
    best_name = None
    best_clothes_score = 0.0
    seen_ids = {}
    for person_id, person_name, _ in unknown_clothes:
        seen_ids[person_id] = person_name

    for person_id, person_name in seen_ids.items():
        last_time = unknown_last_seen.get(person_id)
        if last_time is None or abs(clip_seconds - last_time) > CLOTHES_MEMORY_SECONDS:
            continue
        face_score = best_score_for_person(averaged_face, person_id, unknown_people)
        if face_score < UNKNOWN_WEAK_THRESHOLD:
            continue
        clothes_score = best_score_for_person(averaged_clothes, person_id, unknown_clothes)
        if clothes_score >= CLOTHES_THRESHOLD and clothes_score > best_clothes_score:
            best_clothes_score = clothes_score
            best_id = person_id
            best_name = person_name

    return best_id, best_name, best_clothes_score

def record_new_unknown(frame, face, fingerprint, clothes_vector, unknown_people, unknown_clothes):
    """Save a never-before-seen Unknown person to SQLite and return (id, name)."""
    unknown_number = db.next_unknown_number(DB_PATH)
    person_name = f"Unknown {unknown_number}"
    person_id = db.add_person(DB_PATH, person_name, "unknown", "")
    crop_path = save_face_crop(frame, face, person_id)
    db.update_person_crop(DB_PATH, person_id, crop_path)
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
    cv2.putText(
        frame,
        label,
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        FPS_TEXT_COLOR,
        2,
    )

def draw_face_label(frame, face, label_text, box_color):
    """Draw a colored box and name or Unknown label above a detected face."""
    left = int(face[0])
    top = int(face[1])
    width = int(face[2])
    height = int(face[3])

    cv2.rectangle(frame, (left, top), (left + width, top + height), box_color, 2)
    text_y = max(top - 8, 20)
    cv2.putText(
        frame,
        label_text,
        (left, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        box_color,
        2,
    )

def draw_torso_debug_box(frame, face):
    """Draw the estimated torso box in blue when DRAW_TORSO_BOX is enabled."""
    box = faces.torso_box(frame, face, MIN_TORSO_PIXELS)
    if box is None:
        return
    left, top, right, bottom = box
    cv2.rectangle(frame, (left, top), (right, bottom), TORSO_COLOR, 2)

def box_iou(box_a, box_b):
    """Return intersection-over-union between two [x, y, width, height] boxes."""
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2 = ax1 + aw
    ay2 = ay1 + ah
    bx2 = bx1 + bw
    by2 = by1 + bh

    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter_area = inter_w * inter_h
    union_area = aw * ah + bw * bh - inter_area
    if union_area <= 0.0:
        return 0.0
    return inter_area / union_area

def match_or_create_track(face, tracks, matched_indices):
    """Match a detected face to the highest-IoU track or start a new track."""
    face_box = [float(face[0]), float(face[1]), float(face[2]), float(face[3])]
    best_index = None
    best_iou = 0.0

    for index, track in enumerate(tracks):
        if index in matched_indices:
            continue
        iou = box_iou(face_box, track["box"])
        if iou >= TRACK_IOU_MIN and iou > best_iou:
            best_iou = iou
            best_index = index

    if best_index is not None:
        track = tracks[best_index]
        track["box"] = face_box
        track["missed_frames"] = 0
        matched_indices.add(best_index)
        return track

    new_track = {
        "box": face_box,
        "missed_frames": 0,
        "fingerprints": [],
        "clothes_fingerprints": [],
        "person_id": None,
        "person_name": None,
        "is_known": False,
        "score": 0.0,
    }
    tracks.append(new_track)
    matched_indices.add(len(tracks) - 1)
    return new_track

def prune_missed_tracks(tracks, matched_indices):
    """Increment missed counts on unmatched tracks and drop tracks missing too long."""
    kept_tracks = []
    for index, track in enumerate(tracks):
        if index not in matched_indices:
            track["missed_frames"] = track["missed_frames"] + 1
        if track["missed_frames"] <= TRACK_MAX_MISSED:
            kept_tracks.append(track)
    tracks[:] = kept_tracks

def decide_track_identity(
    frame,
    face,
    averaged_face,
    averaged_clothes,
    known_people,
    unknown_people,
    unknown_clothes,
    unknown_last_seen,
    clip_seconds,
    use_clothes,
):
    """Decide Known (face only), existing Unknown (face or clothes), or new Unknown once."""
    person_id, person_name, score, second_score = best_known_match(averaged_face, known_people)
    if person_id is not None and score >= MATCH_THRESHOLD and (score - second_score) >= MATCH_MARGIN:
        return person_id, person_name, score, True

    person_id, person_name, score = best_person_match(averaged_face, unknown_people)
    if person_id is not None and score >= UNKNOWN_MATCH_THRESHOLD:
        maybe_add_unknown_fingerprint(person_id, person_name, averaged_face, score, unknown_people)
        if use_clothes:
            maybe_add_clothes_fingerprint(person_id, person_name, averaged_clothes, unknown_clothes)
        return person_id, person_name, score, False

    if use_clothes:
        clothes_id, clothes_name, _ = match_unknown_by_clothes(
            averaged_face,
            averaged_clothes,
            unknown_people,
            unknown_clothes,
            unknown_last_seen,
            clip_seconds,
        )
        if clothes_id is not None:
            face_score = best_score_for_person(averaged_face, clothes_id, unknown_people)
            maybe_add_unknown_fingerprint(clothes_id, clothes_name, averaged_face, face_score, unknown_people)
            maybe_add_clothes_fingerprint(clothes_id, clothes_name, averaged_clothes, unknown_clothes)
            return clothes_id, clothes_name, face_score, False

    person_id, person_name = record_new_unknown(
        frame,
        face,
        averaged_face,
        averaged_clothes if use_clothes else None,
        unknown_people,
        unknown_clothes,
    )
    return person_id, person_name, score, False

def process_tracked_face(
    frame,
    face,
    track,
    recognizer,
    known_people,
    unknown_people,
    unknown_clothes,
    unknown_last_seen,
    clip_seconds,
    use_clothes,
):
    """Collect good-face and clothes votes until decided, then keep the track identity."""
    if not faces.is_good_face(face, GOOD_DETECT_SCORE, GOOD_FACE_PIXELS, GOOD_NOSE_OFFSET_RATIO):
        return None, "...", GREY_COLOR

    if track["person_id"] is None:
        fingerprint = faces.make_fingerprint(recognizer, frame, face)
        track["fingerprints"].append(fingerprint)
        if use_clothes and len(track["clothes_fingerprints"]) < MAX_CLOTHES_FINGERPRINTS:
            clothes_vector = faces.clothes_fingerprint(frame, face, MIN_TORSO_PIXELS)
            if clothes_vector is not None:
                track["clothes_fingerprints"].append(clothes_vector)

        if len(track["fingerprints"]) < VOTES_NEEDED:
            return None, "Analysing", GREY_COLOR

        averaged_face = faces.average_fingerprints(track["fingerprints"])
        averaged_clothes = (
            faces.average_fingerprints(track["clothes_fingerprints"])
            if use_clothes and track["clothes_fingerprints"]
            else None
        )
        person_id, person_name, score, is_known = decide_track_identity(
            frame,
            face,
            averaged_face,
            averaged_clothes,
            known_people,
            unknown_people,
            unknown_clothes,
            unknown_last_seen,
            clip_seconds,
            use_clothes,
        )
        track["person_id"] = person_id
        track["person_name"] = person_name
        track["is_known"] = is_known
        track["score"] = score

    if not track["is_known"]:
        unknown_last_seen[track["person_id"]] = clip_seconds

    if track["is_known"]:
        return track["person_id"], f"{track['person_name']} ({track['score']:.2f})", KNOWN_COLOR
    return track["person_id"], track["person_name"], UNKNOWN_COLOR

def handle_frame(
    frame,
    detector,
    recognizer,
    known_people,
    unknown_people,
    unknown_clothes,
    unknown_last_seen,
    last_seen_seconds,
    tracks,
    clip_seconds,
):
    """Detect faces, track them across frames, and record appearances once decided."""
    detected_faces = faces.detect_faces(detector, frame, MIN_FACE_PIXELS)
    matched_indices = set()

    for face in detected_faces:
        if DRAW_TORSO_BOX:
            draw_torso_debug_box(frame, face)
        track = match_or_create_track(face, tracks, matched_indices)
        decided_id, label_text, box_color = process_tracked_face(
            frame,
            face,
            track,
            recognizer,
            known_people,
            unknown_people,
            unknown_clothes,
            unknown_last_seen,
            clip_seconds,
            USE_CLOTHES,
        )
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
            if not filename.lower().endswith((".pgm", ".jpg", ".jpeg", ".png")):
                continue
            frame_stem = os.path.splitext(filename)[0]
            if frame_stem not in frame_to_people:
                frame_to_people[frame_stem] = []
            frame_to_people[frame_stem].append(real_id)

    single_faces = {}
    for frame_stem, people_ids in frame_to_people.items():
        # Only single-person frames give an unambiguous ground-truth label per face.
        if len(people_ids) == 1:
            single_faces[frame_stem] = people_ids[0]
    return single_faces

def collect_measure_samples(sequence_folders, groundtruth_by_frame, detector, recognizer, known_people, use_clothes):
    """Run S11 tracked matching over ChokePoint frames and collect evaluation records."""
    unknown_people = []
    unknown_clothes = []
    unknown_last_seen = {}
    tracks = []
    decided_samples = []
    all_gt_outcomes = []
    frame_index = 0

    for folder in sequence_folders:
        if not os.path.isdir(folder):
            print(f"Error: ChokePoint sequence folder not found at '{folder}'.")
            raise SystemExit(1)

        for filename in sorted(os.listdir(folder)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            frame_index = frame_index + 1
            frame_stem = os.path.splitext(filename)[0]
            real_id = groundtruth_by_frame.get(frame_stem)
            if real_id is None:
                continue

            frame = cv2.imread(os.path.join(folder, filename))
            if frame is None:
                continue
            detected_faces = faces.detect_faces(detector, frame, MIN_FACE_PIXELS)
            # Skip frames with 0 or 2+ detections so we never pair the wrong face with real_id.
            if len(detected_faces) != 1:
                continue

            face = detected_faces[0]
            matched_indices = set()
            track = match_or_create_track(face, tracks, matched_indices)
            clip_seconds = frame_index / MEASURE_FPS
            decided_id, _, _ = process_tracked_face(
                frame,
                face,
                track,
                recognizer,
                known_people,
                unknown_people,
                unknown_clothes,
                unknown_last_seen,
                clip_seconds,
                use_clothes,
            )
            prune_missed_tracks(tracks, matched_indices)

            assigned_name = track["person_name"] if decided_id is not None else None
            all_gt_outcomes.append((real_id, assigned_name, track["is_known"]))
            if decided_id is not None:
                fingerprint = faces.make_fingerprint(recognizer, frame, face)
                decided_samples.append((real_id, assigned_name, fingerprint))

    return decided_samples, all_gt_outcomes

def print_score_group_stats(group_label, scores):
    """Print count, min, 10th percentile, median, 90th percentile, and max for scores."""
    if not scores:
        print(f"{group_label}: count=0")
        return
    values = np.array(scores, dtype=np.float32)
    print(
        f"{group_label}: count={len(values)} | "
        f"min={float(np.min(values)):.4f} | "
        f"p10={float(np.percentile(values, PERCENTILE_LOW)):.4f} | "
        f"median={float(np.percentile(values, PERCENTILE_MID)):.4f} | "
        f"p90={float(np.percentile(values, PERCENTILE_HIGH)):.4f} | "
        f"max={float(np.max(values)):.4f}"
    )

def summarize_cosine_scores(samples):
    """Compute pairwise cosine scores for same-person and different-person frame pairs."""
    same_person_scores = []
    diff_person_scores = []
    total = len(samples)

    for index_a in range(total):
        real_a, _, vector_a = samples[index_a]
        for index_b in range(index_a + 1, total):
            real_b, _, vector_b = samples[index_b]
            score = faces.cosine_score(vector_a, vector_b)
            if real_a == real_b:
                same_person_scores.append(score)
            else:
                diff_person_scores.append(score)

    print_score_group_stats("SAME real person", same_person_scores)
    print_score_group_stats("DIFFERENT real people", diff_person_scores)

def summarize_identity_cards(samples):
    """Count cards per real person and wrong merges across assigned identities."""
    real_to_identities = {}
    identity_to_reals = {}

    for real_id, assigned_name, _ in samples:
        if real_id not in real_to_identities:
            real_to_identities[real_id] = set()
        real_to_identities[real_id].add(assigned_name)

        if assigned_name not in identity_to_reals:
            identity_to_reals[assigned_name] = set()
        identity_to_reals[assigned_name].add(real_id)

    num_real_people = len(real_to_identities)
    num_identities = len(identity_to_reals)
    total_cards_assigned = sum(len(cards) for cards in real_to_identities.values())
    avg_cards = total_cards_assigned / num_real_people if num_real_people else 0.0
    wrong_merges = sum(1 for reals in identity_to_reals.values() if len(reals) > 1)

    print(
        f"Real people: {num_real_people} | "
        f"Identities (cards): {num_identities} | "
        f"Avg cards per real person: {avg_cards:.2f}"
    )
    print(f"Wrong merges (identities with >1 real person): {wrong_merges}")

def summarize_known_recall(all_gt_outcomes, known_people):
    """Print Known recall and stranger false positives across all evaluated GT faces."""
    enrolled_names = {name for _, name, _ in known_people}
    known_total = 0
    known_correct = 0
    stranger_total = 0
    stranger_false_known = 0

    for real_id, assigned_name, is_known in all_gt_outcomes:
        if real_id in enrolled_names:
            known_total = known_total + 1
            if assigned_name == real_id:
                known_correct = known_correct + 1
        else:
            stranger_total = stranger_total + 1
            if is_known:
                stranger_false_known = stranger_false_known + 1

    known_pct = (100.0 * known_correct / known_total) if known_total else 0.0
    print(
        f"Known recall: {known_correct}/{known_total} ({known_pct:.1f}%) | "
        f"Stranger false positives: {stranger_false_known}/{stranger_total}"
    )

def check_known_people_db(db_path):
    """Verify the main database holds exactly 15 Known people with no duplicate names."""
    if not os.path.exists(db_path):
        print(f"Known DB check: database not found at '{db_path}'. Run python app.py once first.")
        return
    rows = db.list_people(db_path)
    known_names = [row[1] for row in rows if row[2] == "known"]
    unique_names = set(known_names)
    status = "PASS" if len(known_names) == EXPECTED_KNOWN_COUNT and len(unique_names) == EXPECTED_KNOWN_COUNT else "FAIL"
    print(
        f"Known DB check [{status}]: {len(known_names)} known row(s), "
        f"{len(unique_names)} unique name(s) (expected {EXPECTED_KNOWN_COUNT})."
    )

def measure_one_mode(detector, recognizer, sequence_folders, groundtruth_by_frame, use_clothes):
    """Run --measure in a clean temporary DB for USE_CLOTHES False or True."""
    global DB_PATH, FACES_FOLDER, FRAMES_FOLDER
    print(f"\n=== Measuring with USE_CLOTHES = {use_clothes} ===")

    # Measure inside a temporary folder so --measure never alters data/app.db.
    temp_dir = tempfile.mkdtemp()
    orig_db_path = DB_PATH
    orig_faces_folder = FACES_FOLDER
    orig_frames_folder = FRAMES_FOLDER
    try:
        DB_PATH = os.path.join(temp_dir, "measure.db")
        FACES_FOLDER = os.path.join(temp_dir, "faces")
        FRAMES_FOLDER = os.path.join(temp_dir, "frames")
        ensure_data_folders()
        db.init_db(DB_PATH)
        known_people = sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer)
        decided_samples, all_gt_outcomes = collect_measure_samples(
            sequence_folders,
            groundtruth_by_frame,
            detector,
            recognizer,
            known_people,
            use_clothes,
        )
    finally:
        DB_PATH = orig_db_path
        FACES_FOLDER = orig_faces_folder
        FRAMES_FOLDER = orig_frames_folder
        shutil.rmtree(temp_dir)

    print(
        f"Evaluated {len(all_gt_outcomes)} single-person ground-truth face(s) "
        f"({len(decided_samples)} decided)."
    )
    summarize_known_recall(all_gt_outcomes, known_people)
    summarize_cosine_scores(decided_samples)
    summarize_identity_cards(decided_samples)

def run_measure(clip_name=None):
    """Run --measure on the chosen CLIP_FILE (or command-line clip name) with frozen constants."""
    target_clip = clip_name or CLIP_FILE
    if target_clip not in CLIP_SEQUENCES:
        print(f"Error: no ChokePoint sequence mapping for '{target_clip}' in CLIP_SEQUENCES.")
        raise SystemExit(1)

    groundtruth_folder, sequence_folders = CLIP_SEQUENCES[target_clip]
    print(f"Clip selected: {target_clip}")
    check_known_people_db(DB_PATH)
    detector, recognizer = faces.load_models(
        DETECTOR_MODEL_PATH,
        RECOGNIZER_MODEL_PATH,
        DETECT_SCORE,
    )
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

def video_loop(source):
    """Run face recognition in the background and update the latest JPEG frame."""
    ensure_data_folders()
    db.init_db(DB_PATH)
    detector, recognizer = faces.load_models(
        DETECTOR_MODEL_PATH,
        RECOGNIZER_MODEL_PATH,
        DETECT_SCORE,
    )
    known_people = sync_known_people_to_db(KNOWN_FOLDER, detector, recognizer)
    unknown_people = db.load_fingerprints_by_kind(DB_PATH, "unknown", source="face")
    unknown_clothes = db.load_fingerprints_by_kind(DB_PATH, "unknown", source="clothes")
    print(f"Loaded {len(unknown_people)} saved Unknown face fingerprint(s) from database.")

    global latest_raw_frame, stream_ended
    stream_ended = False
    latest_raw_frame = None

    is_rtsp = source.startswith("rtsp://")
    clip_duration = get_clip_duration(CLIP_FILE) if is_rtsp else 0.0
    capture = open_video(source)
    threading.Thread(target=read_frames_loop, args=(capture, is_rtsp), daemon=True).start()
    stream_start_time = time.time()
    last_seen_seconds = {}
    unknown_last_seen = {}
    tracks = []
    fps_frame_count = 0
    window_start_time = time.time()
    frames_per_second = 0.0

    while True:
        if stream_ended:
            break
        with raw_frame_lock:
            frame = None if latest_raw_frame is None else latest_raw_frame.copy()
        if frame is None:
            time.sleep(0.005)
            continue

        clip_seconds = (time.time() - stream_start_time) % max(clip_duration, 1.0) if is_rtsp else (time.time() - stream_start_time)

        handle_frame(
            frame,
            detector,
            recognizer,
            known_people,
            unknown_people,
            unknown_clothes,
            unknown_last_seen,
            last_seen_seconds,
            tracks,
            clip_seconds,
        )

        fps_frame_count = fps_frame_count + 1
        elapsed_seconds = time.time() - window_start_time
        if elapsed_seconds >= FPS_REPORT_SECONDS:
            frames_per_second = fps_frame_count / elapsed_seconds
            print(f"FPS: {frames_per_second:.1f}")
            fps_frame_count = 0
            window_start_time = time.time()

        draw_fps(frame, frames_per_second)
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
    return Response(
        generate_live_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )

@web_app.route("/api/people")
def api_people():
    """Return every saved person and their appearance count as JSON."""
    rows = db.list_people(DB_PATH)
    people = []
    for person_id, name, kind, crop_path, appearances in rows:
        people.append(
            {
                "id": person_id,
                "name": name,
                "kind": kind,
                "crop_path": crop_path,
                "appearances": appearances,
            }
        )
    return jsonify(people)

@web_app.route("/api/people/<int:person_id>")
def api_person_detail(person_id):
    """Return one person and all of their recorded appearances as JSON."""
    person_row = None
    for row in db.list_people(DB_PATH):
        if row[0] == person_id:
            person_row = row
            break
    if person_row is None:
        return jsonify({"error": "Person not found"}), 404

    appearance_rows = db.list_appearances(DB_PATH, person_id)
    appearances = []
    for app_id, clip_seconds, frame_path in appearance_rows:
        appearances.append(
            {
                "id": app_id,
                "clip_seconds": clip_seconds,
                "frame_path": frame_path,
            }
        )

    return jsonify(
        {
            "id": person_row[0],
            "name": person_row[1],
            "kind": person_row[2],
            "crop_path": person_row[3],
            "appearances": appearances,
        }
    )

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
        measure_index = sys.argv.index("--measure")
        clip_arg = sys.argv[measure_index + 1] if len(sys.argv) > measure_index + 1 else None
        run_measure(clip_arg)
    else:
        db.init_db(DB_PATH)
        ensure_data_folders()
        threading.Thread(target=video_loop, args=(VIDEO_SOURCE,), daemon=True).start()
        print(f"Open http://{WEB_HOST}:{WEB_PORT} in your browser.")
        web_app.run(host=WEB_HOST, port=WEB_PORT, threaded=True)