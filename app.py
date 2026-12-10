import csv
import os
import time
import cv2
import faces

# Where to read video frames from (a file path now, an RTSP address in stage S7).
VIDEO_SOURCE = "test.mp4"

# The video clip file used for playback (same as VIDEO_SOURCE until stage S7).
CLIP_FILE = "test.mp4"

# Folder holding one subfolder per enrolled person, e.g. known/Asha/1.jpg.
KNOWN_FOLDER = "known"

# CSV file where stage S4 logs every face's best match score for threshold tuning.
SCORES_CSV_PATH = os.path.join("data", "scores.csv")

# Path to the YuNet face detector model file inside models/.
DETECTOR_MODEL_PATH = os.path.join("models", "face_detection_yunet_2026may.onnx")

# Path to the SFace face recognizer model file inside models/.
RECOGNIZER_MODEL_PATH = os.path.join("models", "face_recognition_sface_2021dec.onnx")

# Minimum cosine similarity score (0 to 1) to call a face Known.
MATCH_THRESHOLD = 0.45

# Minimum confidence score (0 to 1) for YuNet to count a box as a face.
DETECT_SCORE = 0.85

# Ignore detected faces narrower or shorter than this many pixels (too blurry).
MIN_FACE_PIXELS = 40

# How often (in seconds) to recalculate and print the frames-per-second speed.
FPS_REPORT_SECONDS = 1.0

# Title shown at the top of the OpenCV video window.
WINDOW_NAME = "CCTV Face Prototype"

# Box and text color for Known people in BGR order (green).
KNOWN_COLOR = (0, 255, 0)

# Box and text color for Unknown people in BGR order (red).
UNKNOWN_COLOR = (0, 0, 255)

# Text color for the FPS overlay in BGR order (green).
FPS_TEXT_COLOR = (0, 255, 0)


def open_video(source):
    """Open the video source or stop with a clear message if it fails."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"Error: could not open video '{source}'.")
        print("Make sure test.mp4 is inside your project folder.")
        raise SystemExit(1)
    return capture


def open_scores_file(csv_path):
    """Create data/ if needed and open scores.csv with its header row."""
    folder = os.path.dirname(csv_path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    # newline="" prevents blank lines between rows on Windows.
    score_file = open(csv_path, "w", newline="", encoding="utf-8")
    score_writer = csv.writer(score_file)
    score_writer.writerow(["frame_number", "clip_seconds", "best_known_name", "score", "label"])
    return score_file, score_writer


def load_known_people(known_folder, detector, recognizer):
    """Load enrolment photos from known/<name>/ and return (name, fingerprint) pairs."""
    if not os.path.isdir(known_folder):
        print(f"Error: '{known_folder}/' folder not found.")
        raise SystemExit(1)

    known_people = []
    person_count = 0
    for person_name in sorted(os.listdir(known_folder)):
        person_dir = os.path.join(known_folder, person_name)
        if not os.path.isdir(person_dir):
            continue

        loaded_for_person = 0
        for filename in sorted(os.listdir(person_dir)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                continue
            image_path = os.path.join(person_dir, filename)
            image = cv2.imread(image_path)
            if image is None:
                continue

            found_faces = faces.detect_faces(detector, image, MIN_FACE_PIXELS)
            if not found_faces:
                print(f"Warning: no face found in '{image_path}', skipping.")
                continue

            fingerprint = faces.make_fingerprint(recognizer, image, found_faces[0])
            known_people.append((person_name, fingerprint))
            loaded_for_person = loaded_for_person + 1

        if loaded_for_person > 0:
            person_count = person_count + 1

    if not known_people:
        print(f"Error: '{known_folder}/' is empty or has no readable face photos.")
        print("Add folders like known/Asha/1.jpg with clear face photos first.")
        raise SystemExit(1)

    print(f"Loaded {len(known_people)} photo(s) for {person_count} known person(s).")
    return known_people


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
    frame_number,
    clip_seconds,
    score_writer,
):
    """Detect faces, log similarity scores, and draw Known or Unknown labels."""
    detected_faces = faces.detect_faces(detector, frame, MIN_FACE_PIXELS)
    for face in detected_faces:
        fingerprint = faces.make_fingerprint(recognizer, frame, face)
        person_name, score = faces.best_match(fingerprint, known_people)

        # Calling a stranger Known is worse than missing someone, so require >= threshold.
        if person_name is not None and score >= MATCH_THRESHOLD:
            decision = "Known"
            label_text = f"{person_name} ({score:.2f})"
            box_color = KNOWN_COLOR
        else:
            decision = "Unknown"
            label_text = f"Unknown ({score:.2f})"
            box_color = UNKNOWN_COLOR

        print(f"Frame {frame_number} ({clip_seconds:.2f}s): {decision} | best={person_name} score={score:.4f}")
        score_writer.writerow([frame_number, f"{clip_seconds:.2f}", person_name or "", f"{score:.4f}", decision])
        draw_face_label(frame, face, label_text, box_color)


def video_loop(source):
    """Load models and known people, then play the video and log face scores."""
    detector, recognizer = faces.load_models(
        DETECTOR_MODEL_PATH,
        RECOGNIZER_MODEL_PATH,
        DETECT_SCORE,
    )
    known_people = load_known_people(KNOWN_FOLDER, detector, recognizer)
    capture = open_video(source)
    # Fall back to 30 fps if a video file or stream does not report its frame rate.
    video_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    score_file, score_writer = open_scores_file(SCORES_CSV_PATH)

    frame_number = 0
    fps_frame_count = 0
    window_start_time = time.time()
    frames_per_second = 0.0

    print(f"Playing '{source}'. Logging scores to '{SCORES_CSV_PATH}'. Press 'q' to quit.")

    while True:
        read_ok, frame = capture.read()
        if not read_ok:
            print("Reached the end of the video.")
            break

        frame_number = frame_number + 1
        clip_seconds = frame_number / video_fps
        handle_frame(
            frame,
            detector,
            recognizer,
            known_people,
            frame_number,
            clip_seconds,
            score_writer,
        )

        fps_frame_count = fps_frame_count + 1
        elapsed_seconds = time.time() - window_start_time
        if elapsed_seconds >= FPS_REPORT_SECONDS:
            frames_per_second = fps_frame_count / elapsed_seconds
            print(f"FPS: {frames_per_second:.1f}")
            fps_frame_count = 0
            window_start_time = time.time()

        draw_fps(frame, frames_per_second)
        cv2.imshow(WINDOW_NAME, frame)

        # & 0xFF keeps only the last 8 bits so the key check works across operating systems.
        key_pressed = cv2.waitKey(1) & 0xFF
        if key_pressed == ord("q"):
            break

    score_file.close()
    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    video_loop(VIDEO_SOURCE)
