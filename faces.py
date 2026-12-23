import os
import cv2
import numpy as np

_index_cache = {}

def load_models(detector_path, recognizer_path, detect_score, dnn_threads=0):
    """Load YuNet and SFace models or stop with a clear message if missing."""
    if dnn_threads > 0:
        cv2.setNumThreads(dnn_threads)
    if not os.path.exists(detector_path):
        print(f"Error: face detector model not found at '{detector_path}'.")
        print("Download the YuNet .onnx file into your models/ folder first.")
        raise SystemExit(1)

    if not os.path.exists(recognizer_path):
        print(f"Error: face recognizer model not found at '{recognizer_path}'.")
        print("Download the SFace .onnx file into your models/ folder first.")
        raise SystemExit(1)

    detector = cv2.FaceDetectorYN.create(detector_path, "", (320, 320), detect_score)
    recognizer = cv2.FaceRecognizerSF.create(recognizer_path, "")
    return detector, recognizer

def resize_for_detect(frame, max_width):
    """Shrink frame to at most max_width with INTER_AREA and return (img, sx, sy)."""
    h, w = frame.shape[:2]
    if max_width <= 0 or w <= max_width:
        return frame, 1.0, 1.0
    small_h = max(1, int(round(h * (max_width / float(w)))))
    small = cv2.resize(frame, (max_width, small_h), interpolation=cv2.INTER_AREA)
    return small, w / float(max_width), h / float(small_h)

def scale_detection(face, scale_x, scale_y):
    """Scale detected box and 5 landmarks back to full-frame pixel coordinates."""
    if scale_x == 1.0 and scale_y == 1.0:
        return face
    scaled = face.copy()
    scaled[0:14:2] *= scale_x
    scaled[1:14:2] *= scale_y
    return scaled

def crop_for_refine(frame, face, pad_ratio):
    """Return (x0, y0, full_res_crop) padded by pad_ratio around face, or (0, 0, None)."""
    fh, fw = frame.shape[:2]
    x, y, w, h = float(face[0]), float(face[1]), float(face[2]), float(face[3])
    px, py = pad_ratio * w, pad_ratio * h
    x0, y0 = max(0, int(x - px)), max(0, int(y - py))
    x1, y1 = min(fw, int(x + w + px)), min(fh, int(y + h + py))
    crop = frame[y0:y1, x0:x1]
    return (x0, y0, crop) if crop.shape[0] >= 16 and crop.shape[1] >= 16 else (0, 0, None)

def refine_one_face(detector, frame, face, pad_ratio):
    """Re-detect face inside a padded full-resolution crop to refine 5 landmarks."""
    x0, y0, crop = crop_for_refine(frame, face, pad_ratio)
    if crop is None:
        return face
    detector.setInputSize((crop.shape[1], crop.shape[0]))
    _, raw_crop = detector.detect(crop)
    if raw_crop is None or len(raw_crop) == 0:
        return face
    tcx, tcy = float(face[0]) + 0.5 * float(face[2]) - x0, float(face[1]) + 0.5 * float(face[3]) - y0
    best = min(raw_crop, key=lambda r: (float(r[0]) + 0.5 * float(r[2]) - tcx) ** 2 + (float(r[1]) + 0.5 * float(r[3]) - tcy) ** 2)
    refined = face.copy()
    refined[4:14:2] = best[4:14:2] + x0
    refined[5:14:2] = best[5:14:2] + y0
    return refined

def detect_faces(detector, frame, min_face_pixels, max_width=0, refine_pad=0.0, refine_min_scale=1.6):
    """Find faces on an optionally downscaled frame and filter by full-res pixels."""
    small, sx, sy = resize_for_detect(frame, max_width)
    detector.setInputSize((small.shape[1], small.shape[0]))
    _, raw_faces = detector.detect(small)
    if raw_faces is None:
        return []
    need_refine = refine_pad > 0.0 and max(sx, sy) >= refine_min_scale
    kept = []
    for raw_face in raw_faces:
        face = scale_detection(raw_face, sx, sy)
        if int(face[2]) >= min_face_pixels and int(face[3]) >= min_face_pixels:
            kept.append(refine_one_face(detector, frame, face, refine_pad) if need_refine else face)
    return kept

def is_good_face(face, min_score=0.9, min_pixels=60, max_nose_offset=0.25):
    """Return True only when a face is sharp, large enough, and roughly frontal."""
    # YuNet stores confidence at index 14 and width/height at indices 2 and 3.
    if float(face[14]) < min_score:
        return False
    if float(face[2]) < min_pixels or float(face[3]) < min_pixels:
        return False

    # YuNet landmarks: right eye (4,5), left eye (6,7), nose tip (8,9).
    right_eye_x = float(face[4])
    left_eye_x = float(face[6])
    nose_x = float(face[8])
    eye_distance = abs(left_eye_x - right_eye_x)
    if eye_distance <= 0.0:
        return False

    eye_midpoint_x = (right_eye_x + left_eye_x) / 2.0
    return abs(nose_x - eye_midpoint_x) <= max_nose_offset * eye_distance

def is_usable_face(face, min_score=0.80, min_pixels=44, max_nose_offset=0.40):
    """Return True for relaxed-gate faces usable only for Known-person matching."""
    return is_good_face(face, min_score, min_pixels, max_nose_offset)

def torso_box(frame, face, min_torso_pixels=20):
    """Return clipped (left, top, right, bottom) torso box below face, or None if too small."""
    frame_height, frame_width = frame.shape[:2]
    x = float(face[0])
    y = float(face[1])
    w = float(face[2])
    h = float(face[3])

    left = max(0, int(x - 0.5 * w))
    right = min(frame_width, int(x + 1.5 * w))
    top = max(0, int(y + 1.3 * h))
    bottom = min(frame_height, int(y + 3.0 * h))

    if (right - left) < min_torso_pixels or (bottom - top) < min_torso_pixels:
        return None
    return left, top, right, bottom

def clothes_fingerprint(frame, face, min_torso_pixels=20):
    """Return a normalised 72-bin HSV histogram of the torso below face, or None."""
    box = torso_box(frame, face, min_torso_pixels)
    if box is None:
        return None
    left, top, right, bottom = box
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return None

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # Grey, black, and white clothes have no reliable hue, so saturation and brightness bins matter.
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 3, 3], [0, 180, 0, 256, 0, 256])
    vector = hist.flatten().astype(np.float32)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return None
    return vector / norm

def make_fingerprint(recognizer, frame, face):
    """Align a detected face and turn it into a 128-number float32 fingerprint."""
    aligned_face = recognizer.alignCrop(frame, face)
    raw_feature = recognizer.feature(aligned_face)
    return raw_feature.flatten().astype(np.float32)

def average_fingerprints(fingerprints):
    """Normalise each fingerprint, average them, and normalise the result."""
    normalized = []
    for vector in fingerprints:
        norm = float(np.linalg.norm(vector))
        if norm > 0.0:
            normalized.append(vector / norm)
    if not normalized:
        return None
    mean_vector = np.mean(normalized, axis=0).astype(np.float32)
    mean_norm = float(np.linalg.norm(mean_vector))
    if mean_norm > 0.0:
        mean_vector = mean_vector / mean_norm
    return mean_vector

def cosine_score(fingerprint_a, fingerprint_b):
    """Return the cosine similarity between two fingerprints (higher means more alike)."""
    norm_a = float(np.linalg.norm(fingerprint_a))
    norm_b = float(np.linalg.norm(fingerprint_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(fingerprint_a, fingerprint_b) / (norm_a * norm_b))

def best_match(fingerprint, people):
    """Find the closest (name, score) in a list of (name, stored_fingerprint) pairs."""
    best_name = None
    best_score = 0.0

    for person_name, stored_fingerprint in people:
        score = cosine_score(fingerprint, stored_fingerprint)
        if score > best_score:
            best_score = score
            best_name = person_name

    return best_name, best_score

def normalize_rows(vectors):
    """Stack float32 vectors into a row-normalised (N, D) NumPy matrix."""
    if not vectors:
        return np.empty((0, 0), dtype=np.float32)
    mat = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0.0, norms, 1.0).astype(np.float32)
    return (mat / norms).astype(np.float32)

def invalidate_index(people_with_ids):
    """Clear the cached NumPy matrix when people_with_ids is rewritten in place."""
    _index_cache.pop(id(people_with_ids), None)

def build_fp_index(people_with_ids):
    """Build and cache (ids_array, names_list, norm_matrix) for vectorised lookup."""
    if not people_with_ids:
        entry = (np.empty(0, dtype=np.int64), [], np.empty((0, 0), dtype=np.float32))
    else:
        ids = np.array([p[0] for p in people_with_ids], dtype=np.int64)
        names = [p[1] for p in people_with_ids]
        mat = normalize_rows([p[2] for p in people_with_ids])
        entry = (ids, names, mat)
    _index_cache[id(people_with_ids)] = entry
    return entry

def get_fp_index(people_with_ids):
    """Return synced (ids, names, norm_matrix), extending incrementally on appends."""
    cached = _index_cache.get(id(people_with_ids))
    if cached is None or len(people_with_ids) < len(cached[1]):
        return build_fp_index(people_with_ids)
    ids, names, mat = cached
    n_old, n_new = len(names), len(people_with_ids)
    if n_old == n_new:
        return cached
    tail = people_with_ids[n_old:]
    new_ids = np.concatenate([ids, np.array([p[0] for p in tail], dtype=np.int64)])
    new_names = names + [p[1] for p in tail]
    tail_mat = normalize_rows([p[2] for p in tail])
    new_mat = np.vstack([mat, tail_mat]) if mat.size else tail_mat
    entry = (new_ids, new_names, new_mat)
    _index_cache[id(people_with_ids)] = entry
    return entry

def similarity_scores(fingerprint, people_with_ids):
    """Return (ids_array, names_list, 1D cosine_scores) via one matrix multiply."""
    ids, names, mat = get_fp_index(people_with_ids)
    if mat.size == 0:
        return ids, names, np.empty(0, dtype=np.float32)
    norm = float(np.linalg.norm(fingerprint))
    if norm == 0.0:
        return ids, names, np.zeros(len(names), dtype=np.float32)
    q = (np.asarray(fingerprint, dtype=np.float32) / norm)
    return ids, names, mat @ q

def matrix_best_match(fingerprint, people_with_ids):
    """Return (best_id, best_name, best_score) using vectorised cosine lookup."""
    ids, names, scores = similarity_scores(fingerprint, people_with_ids)
    if scores.size == 0:
        return None, None, 0.0
    idx = int(np.argmax(scores))
    score = float(scores[idx])
    return (int(ids[idx]), names[idx], score) if score > 0.0 else (None, None, 0.0)

def matrix_person_max(fingerprint, person_id, people_with_ids):
    """Return maximum cosine score for person_id via vectorised mask."""
    ids, _, scores = similarity_scores(fingerprint, people_with_ids)
    if scores.size == 0:
        return 0.0
    mask = ids == person_id
    return max(0.0, float(scores[mask].max())) if np.any(mask) else 0.0

def matrix_top2_known(fingerprint, known_people):
    """Return (best_id, best_name, best_score, second_best) across distinct people."""
    ids, names, scores = similarity_scores(fingerprint, known_people)
    if scores.size == 0:
        return None, None, 0.0, 0.0
    best_by_pid, pname_by_pid = {}, {}
    for pid, name, sc in zip(ids.tolist(), names, scores.tolist()):
        pname_by_pid[pid] = name
        if pid not in best_by_pid or sc > best_by_pid[pid]:
            best_by_pid[pid] = sc
    ranked = sorted(best_by_pid.items(), key=lambda x: x[1], reverse=True)
    best_id, best_sc = ranked[0]
    sec_sc = ranked[1][1] if len(ranked) > 1 else 0.0
    return best_id, pname_by_pid[best_id], best_sc, sec_sc

def matrix_person_count(person_id, people_with_ids):
    """Return number of stored fingerprints for person_id using cached ID array."""
    ids, _, _ = get_fp_index(people_with_ids)
    return int(np.count_nonzero(ids == person_id)) if ids.size else 0

def candidate_merge_pairs(averaged_items, recent_count, threshold):
    """Return sorted (keep_idx, drop_idx, score) pairs above threshold via matrix dot."""
    if len(averaged_items) < 2:
        return []
    mat = normalize_rows([item[2] for item in averaged_items])
    n = len(averaged_items)
    start = max(0, n - recent_count) if recent_count > 0 and recent_count < n else 0
    sim = mat[start:] @ mat.T
    rows, cols = np.where(sim >= threshold)
    seen, pairs = set(), []
    for r_off, c in zip(rows.tolist(), cols.tolist()):
        g = start + r_off
        if g != c:
            pair = (c, g) if c < g else (g, c)
            if pair not in seen:
                seen.add(pair)
                pairs.append((pair[0], pair[1], float(sim[r_off, c])))
    pairs.sort(key=lambda x: (x[0], x[1]))
    return pairs

if __name__ == "__main__":
    detector_file = os.path.join("models", "face_detection_yunet_2026may.onnx")
    recognizer_file = os.path.join("models", "face_recognition_sface_2021dec.onnx")
    detector, recognizer = load_models(detector_file, recognizer_file, 0.85)

    capture = cv2.VideoCapture("test.mp4")
    if not capture.isOpened():
        print("Error: could not open 'test.mp4'.")
        raise SystemExit(1)

    read_ok, sample_frame = capture.read()
    capture.release()
    if read_ok:
        found_faces = detect_faces(detector, sample_frame, 40)
        print(f"Found {len(found_faces)} face(s) in the first frame of test.mp4.")
        if found_faces:
            sample_fingerprint = make_fingerprint(recognizer, sample_frame, found_faces[0])
            print(f"First face fingerprint length: {len(sample_fingerprint)}")