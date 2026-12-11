import os
import sys
import threading
import time

# Force OpenCV's FFmpeg backend to use TCP for RTSP so Windows does not drop UDP packets.
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

import cv2
from flask import Flask, Response, jsonify, send_file, send_from_directory
import db
import faces

# Where to read video frames from (an RTSP address now, or "test.mp4" for file mode).
VIDEO_SOURCE = "rtsp://localhost:8554/cam1"

# The video clip file used by the web player for click-to-jump playback.
CLIP_FILE = "test.mp4"

# Folder holding one subfolder per enrolled person, e.g. known/Asha/1.jpg.
KNOWN_FOLDER = "known"

# Folder holding the SQLite database and saved face/frame pictures.
DATA_FOLDER = "data"

# SQLite database file path inside data/.
DB_PATH = os.path.join(DATA_FOLDER, "app.db")

# Folder for saved face crop thumbnails shown in the gallery.
FACES_FOLDER = os.path.join(DATA_FOLDER, "faces")

# Folder for full frames saved when a person starts a new appearance.
FRAMES_FOLDER = os.path.join(DATA_FOLDER, "frames")

# Path to the YuNet face detector model file inside models/.
DETECTOR_MODEL_PATH = os.path.join("models", "face_detection_yunet_2026may.onnx")

# Path to the SFace face recognizer model file inside models/.
RECOGNIZER_MODEL_PATH = os.path.join("models", "face_recognition_sface_2021dec.onnx")

# Minimum cosine similarity score (0 to 1) to call a face a match (tuned in stage S4).
MATCH_THRESHOLD = 0.45

# Minimum confidence score (0 to 1) for YuNet to count a box as a face.
DETECT_SCORE = 0.85

# Ignore detected faces narrower or shorter than this many pixels (too blurry).
MIN_FACE_PIXELS = 40

# Seconds a person must be gone before a new appearance is recorded.
NEW_APPEARANCE_GAP_SECONDS = 5

# Seconds before an appearance timestamp where clip playback starts.
JUMP_BACK_SECONDS = 3

# How often (in seconds) to recalculate and print the frames-per-second speed.
FPS_REPORT_SECONDS = 1.0

# Host address for Flask (localhost lets clipboard Copy work in browsers).
WEB_HOST = "127.0.0.1"

# Port number for the local web page.
WEB_PORT = 5000

# Short pause between streamed JPEG frames so /live does not spin the CPU.
STREAM_SLEEP_SECONDS = 0.03

# Box and text color for Known people in BGR order (green).
KNOWN_COLOR = (0, 255, 0)

# Box and text color for Unknown people in BGR order (red).
UNKNOWN_COLOR = (0, 0, 255)

# Text color for the FPS overlay in BGR order (green).
FPS_TEXT_COLOR = (0, 255, 0)

web_app = Flask(__name__)
frame_lock = threading.Lock()
latest_jpeg_bytes = None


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
    return frame_count / clip_fps


def open_video(source):
    """Open the video file or RTSP stream, or stop with a clear message if it fails."""
    capture = cv2.VideoCapture(source)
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
    """Store new known/ people into SQLite once and return all known fingerprints."""
    if not os.path.isdir(known_folder):
        print(f"Error: '{known_folder}/' folder not found.")
        raise SystemExit(1)

    for person_name in sorted(os.listdir(known_folder)):
        person_dir = os.path.join(known_folder, person_name)
        if not os.path.isdir(person_dir):
            continue
        # Skip people already stored in the database on an earlier run.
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
                db.add_fingerprint(DB_PATH, person_id, fingerprint)

    known_people = db.load_fingerprints_by_kind(DB_PATH, "known")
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


def record_new_unknown(frame, face, fingerprint, unknown_people):
    """Save a never-before-seen Unknown person to SQLite and return (id, name)."""
    unknown_number = db.next_unknown_number(DB_PATH)
    person_name = f"Unknown {unknown_number}"
    person_id = db.add_person(DB_PATH, person_name, "unknown", "")
    crop_path = save_face_crop(frame, face, person_id)
    db.update_person_crop(DB_PATH, person_id, crop_path)
    db.add_fingerprint(DB_PATH, person_id, fingerprint)
    unknown_people.append((person_id, person_name, fingerprint))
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
    # OpenCV draws text using (x, y) coordinates where (0, 0) is the top-left corner.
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
    # Keep the text inside the frame even if a face touches the top edge.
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


def handle_frame(
    frame,
    detector,
    recognizer,
    known_people,
    unknown_people,
    last_seen_seconds,
    clip_seconds,
):
    """Detect faces, match Known or persistent Unknowns, and record appearances."""
    detected_faces = faces.detect_faces(detector, frame, MIN_FACE_PIXELS)
    for face in detected_faces:
        fingerprint = faces.make_fingerprint(recognizer, frame, face)
        person_id, person_name, score = best_person_match(fingerprint, known_people)

        if person_id is not None and score >= MATCH_THRESHOLD:
            box_color = KNOWN_COLOR
            label_text = f"{person_name} ({score:.2f})"
        else:
            person_id, person_name, score = best_person_match(fingerprint, unknown_people)
            if person_id is None or score < MATCH_THRESHOLD:
                person_id, person_name = record_new_unknown(frame, face, fingerprint, unknown_people)
            box_color = UNKNOWN_COLOR
            label_text = person_name

        maybe_save_appearance(frame, person_id, person_name, clip_seconds, last_seen_seconds)
        draw_face_label(frame, face, label_text, box_color)


def update_latest_jpeg(frame):
    """Encode frame as JPEG bytes for the /live web stream."""
    global latest_jpeg_bytes
    encoded_ok, jpeg_buffer = cv2.imencode(".jpg", frame)
    if not encoded_ok:
        return
    with frame_lock:
        latest_jpeg_bytes = jpeg_buffer.tobytes()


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
    unknown_people = db.load_fingerprints_by_kind(DB_PATH, "unknown")
    print(f"Loaded {len(unknown_people)} saved Unknown person(s) from database.")

    is_rtsp = source.startswith("rtsp://")
    clip_duration = get_clip_duration(CLIP_FILE) if is_rtsp else 0.0
    capture = open_video(source)
    # Fall back to 30 fps if a video file or stream does not report its frame rate.
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    stream_start_time = time.time()
    last_seen_seconds = {}
    frame_number = 0
    fps_frame_count = 0
    window_start_time = time.time()
    frames_per_second = 0.0

    while True:
        read_ok, frame = capture.read()
        if not read_ok:
            if is_rtsp:
                print("RTSP stream ended or disconnected. Check MediaMTX and ffmpeg.")
                break
            # Rewind file-based video so the live web stream keeps playing in a loop.
            capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame_number = 0
            continue

        frame_number = frame_number + 1
        if is_rtsp:
            # RTSP streams have no file position, so wrap elapsed wall time around the clip length.
            clip_seconds = (time.time() - stream_start_time) % clip_duration
        else:
            clip_seconds = frame_number / video_fps

        handle_frame(
            frame,
            detector,
            recognizer,
            known_people,
            unknown_people,
            last_seen_seconds,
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
    else:
        db.init_db(DB_PATH)
        ensure_data_folders()
        threading.Thread(target=video_loop, args=(VIDEO_SOURCE,), daemon=True).start()
        print(f"Open http://{WEB_HOST}:{WEB_PORT} in your browser.")
        web_app.run(host=WEB_HOST, port=WEB_PORT, threaded=True)