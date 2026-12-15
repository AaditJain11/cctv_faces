# CCTV Face Detection and Recognition Prototype

A small, beginner-friendly Python program that watches a video like a CCTV camera, detects faces, labels them as **Known** (with their name) or **Unknown**, and keeps a clickable gallery of appearances.

## 1. Setup on Windows

1. Install **Python 3.10 or newer** ([python.org](https://www.python.org/)).
2. Install **ffmpeg** ([ffmpeg.org](https://ffmpeg.org/)) and add it to `PATH` (used to build `.mp4` clips and stream the fake RTSP camera).
3. Download **MediaMTX** ([releases](https://github.com/bluenviron/mediamtx/releases)) to `D:\mediamtx\mediamtx.exe` (single-binary RTSP server for fake-camera mode).
4. Install Python dependencies from inside `D:\cctv-faces`:

```powershell
pip install -r requirements.txt
python -c "import cv2, numpy, flask; print('OpenCV:', cv2.__version__)"
```

## 2. Models and Dataset

### Models (`models/`)
Download both `.onnx` files from the OpenCV Zoo and place them in `models/`:
1. **YuNet (face detection):** `face_detection_yunet_2026may.onnx` from [OpenCV Zoo — YuNet](https://github.com/opencv/opencv_zoo/tree/master/models/face_detection_yunet)
2. **SFace (face recognition):** `face_recognition_sface_2021dec.onnx` from [OpenCV Zoo — SFace](https://github.com/opencv/opencv_zoo/tree/master/models/face_recognition_sface)

### ChokePoint Dataset
We use the public **ChokePoint** dataset (Wong et al., 2011):
* Dataset info and licence: [ChokePoint dataset page](https://arma.sourceforge.net/chokepoint)
* Files: [ChokePoint on Zenodo](https://zenodo.org/records/815657)

Download Portal 2 clips and prepare:
* **Enrolment (`known/`):** Pick 15 people from Portal 2 and place 3 `.jpg` photos per person from early clips (`S1`, `S2`) into `known/<name>/` (for example, `known/0001/1.jpg`). Never use a test frame as an enrolment photo.
* **Test clips (`test.mp4`, `test2.mp4`, `test_crowd.mp4`):** Build Baseline H.264 `.mp4` files with zero B-frames and 1-second keyframes (`-g 30`) so RTSP streaming and browser seeking work cleanly:

```powershell
Get-ChildItem "D:\chokepoint\orig\P2E_S3_C1.1\*.jpg", "D:\chokepoint\orig\P2E_S3_C1.2\*.jpg" | Sort-Object FullName | ForEach-Object { "file '$($_.FullName)'" } | Set-Content -Encoding ASCII frames_s3.txt
ffmpeg -f concat -safe 0 -r 30 -i frames_s3.txt -c:v libx264 -profile:v baseline -g 30 -bf 0 -pix_fmt yuv420p test.mp4
```

## 3. Folder Layout

```text
cctv-faces/
  app.py            constants, tracking/matching, video loop, and Flask routes
  faces.py          YuNet detection, face quality checks, SFace & clothes fingerprints
  db.py             SQLite storage for people, fingerprints, and appearances
  index.html        single-page web UI (live feed, gallery, clip jump-to-appearance)
  requirements.txt  Python libraries (opencv-python, numpy, flask)
  README.md         documentation and benchmark tables
  known/            enrolled people folders (3 photos each, kept on --reset)
  models/           YuNet and SFace .onnx model files
  data/             runtime database (app.db), face crops (faces/), frames (frames/)
```

## 4. How to Run

### File Mode
Set `VIDEO_SOURCE = CLIP_FILE` at the top of `app.py`, then run:

```powershell
cd D:\cctv-faces
python app.py
```

Open **`http://127.0.0.1:5000`** in Chrome or Edge.

### Fake-Camera Mode (RTSP)
Keep `VIDEO_SOURCE = "rtsp://localhost:8554/cam1"` in `app.py` and use three PowerShell terminals:

1. **Terminal 1 (MediaMTX):**
```powershell
cd D:\mediamtx
$env:MTX_RTSPTRANSPORTS = "tcp"
$env:MTX_WRITEQUEUESIZE = "4096"
.\mediamtx.exe
```

2. **Terminal 2 (FFmpeg publisher):**
```powershell
cd D:\cctv-faces
ffmpeg -re -stream_loop -1 -i test.mp4 -c copy -f rtsp -rtsp_transport tcp rtsp://localhost:8554/cam1
```

3. **Terminal 3 (Start `app.py` within ~2 seconds of Terminal 2):**
```powershell
cd D:\cctv-faces
python app.py
```

Open **`http://127.0.0.1:5000`** in Chrome or Edge.

### Reset & Measurement
* **Reset database and saved images (keeps `known/`):** `python app.py --reset`
* **Measure duplicate-identity metrics on ChokePoint ground truth:** `python app.py --measure` (or `python app.py --measure test2.mp4`)

## 5. Constants in `app.py`

| Group | Constant | Default | What it does |
| --- | --- | --- | --- |
| **Video** | `VIDEO_SOURCE` | `"rtsp://localhost:8554/cam1"` | Input RTSP URL or local `.mp4` path |
| | `CLIP_FILE` | `"test.mp4"` | Clip served to browser `/clip` and default `--measure` clip |
| | `KNOWN_FOLDER`, `DATA_FOLDER` | `"known"`, `"data"` | Enrolment photos folder and runtime output folder |
| | `DB_PATH`, `FACES_FOLDER`, `FRAMES_FOLDER` | `data/app.db`, `data/faces`, `data/frames` | SQLite DB path and saved crop/frame directories |
| | `DEFAULT_CLIP_FPS`, `MIN_CLIP_DURATION_SECONDS` | `30.0`, `1.0` | Fallback FPS and minimum loop duration for RTSP wrap |
| | `FPS_REPORT_SECONDS`, `READ_WAIT_SECONDS` | `1.0`, `0.005` | Console FPS print interval and idle wait when no frame is ready |
| **Faces** | `DETECTOR_MODEL_PATH`, `RECOGNIZER_MODEL_PATH` | `models/*.onnx` | File paths to YuNet and SFace ONNX models |
| | `DETECT_SCORE`, `MIN_FACE_PIXELS` | `0.85`, `40` | Minimum YuNet score and box width/height to track a face |
| | `GOOD_DETECT_SCORE`, `GOOD_FACE_PIXELS`, `GOOD_NOSE_OFFSET_RATIO` | `0.9`, `60`, `0.25` | Gate requiring sharp, large, mostly frontal faces before matching |
| | `MATCH_THRESHOLD`, `MATCH_MARGIN` | `0.45`, `0.05` | Minimum cosine score and runner-up margin to call a face Known |
| **Tracking** | `TRACK_IOU_MIN`, `TRACK_MAX_MISSED` | `0.3`, `5` | Minimum box overlap to continue a track; missed frames before dropping |
| | `VOTES_NEEDED`, `NEW_APPEARANCE_GAP_SECONDS` | `3`, `5` | Good frames averaged before deciding; gap before logging a new appearance |
| **Unknown people** | `UNKNOWN_MATCH_THRESHOLD` | `0.42` | Cosine score needed to rejoin an existing Unknown person |
| | `MAX_UNKNOWN_FINGERPRINTS`, `NEW_LOOK_BELOW` | `5`, `0.80` | Max saved face looks per Unknown; adds a new look when best score < 0.80 |
| **Clothes** | `USE_CLOTHES`, `DRAW_TORSO_BOX`, `TORSO_COLOR` | `True`, `False`, `(255, 0, 0)` | Enables HSV clothes matching and optional debug torso rectangle |
| | `MIN_TORSO_PIXELS`, `MAX_CLOTHES_FINGERPRINTS` | `20`, `5` | Minimum torso crop size and max saved outfits per Unknown |
| | `UNKNOWN_WEAK_THRESHOLD`, `CLOTHES_THRESHOLD`, `CLOTHES_MEMORY_SECONDS` | `0.30`, `0.90`, `120` | Weak face gate, required clothes correlation, and time window for clothes re-ID |
| **Web** | `WEB_HOST`, `WEB_PORT`, `STREAM_SLEEP_SECONDS` | `"127.0.0.1"`, `5000`, `0.03` | Flask bind address, port, and MJPEG stream frame interval |
| | `KNOWN_COLOR`, `UNKNOWN_COLOR`, `GREY_COLOR`, `FPS_TEXT_COLOR` | BGR tuples | Box and label colors for Known, Unknown, pending tracks, and FPS |
| | `BOX_THICKNESS`, `LABEL_FONT_SCALE`, `FPS_FONT_SCALE`, `FPS_TEXT_POSITION`, `MIN_LABEL_Y`, `LABEL_Y_OFFSET` | `2`, `0.7`, `0.9`, `(10, 30)`, `20`, `8` | OpenCV overlay drawing sizes and label offsets |
| **Measurement** | `CLIP_SEQUENCES`, `MEASURE_FPS`, `EXPECTED_KNOWN_COUNT`, `PERCENTILE_*` | Dict, `30.0`, `15`, `10/50/90` | ChokePoint folder mapping and summary percentile settings for `--measure` |

## 6. Speed Table (Stage S8)

| Step | Change | Why it helps | Measured FPS |
| --- | --- | --- | --- |
| 0 | Baseline: every frame at full `800x600` size | Starting point | ~8–16 FPS (with RTSP drops) |
| 1 | Shrink frames (`DETECTION_SCALE = 0.5`) before detecting | Fewer pixels for YuNet | Included below |
| 2 | Detect only every 3rd frame (`ANALYSE_EVERY_N_FRAMES = 3`) | Reuses boxes on 2 of 3 frames | Included below |
| 3 | Read frames in a separate thread (`read_frames_loop`) | Keeps RTSP buffer clear | Included below |
| 4 | Reuse nearby labels (`REUSE_LABEL_MAX_PIXELS = 25`) | Skips SFace on steady faces | **~15–18 FPS active / ~30 FPS idle** (0 RTSP drops) |

## 7. Accuracy & Measurement Tables

### Threshold Sweep on `P2E_S3_C1` (Stage S4, 1,802 single-person faces)
| `MATCH_THRESHOLD` | Known OK (`/ 950`) | Known missed | Stranger false positives (`/ 852`) |
| --- | --- | --- | --- |
| `0.363` | `934` (`98.3%`) | `16` | `31` |
| `0.420` | `919` (`96.7%`) | `31` | `4` |
| **`0.450` (chosen)** | **`904` (`95.2%`)** | **`46`** | **`1` (`0.12%`)** |
| `0.500` | `837` (`88.1%`) | `113` | `1` |

### Duplicate-Identity Progression (`python app.py --measure` on `P2E_S3_C1`, 1,388 GT faces)
| Metric | Before (S10a) | S10b (Track + Quality + Avg) | S10c (Multi-look + Margin) |
| --- | --- | --- | --- |
| Known recall | `95.2%` (`904/950`) | `52.3%` (`379/725`) | `52.3%` (`379/725`) |
| Strangers wrongly called Known | `1/852` | `0/663` | `0/663` |
| SAME person median / p10 / p90 | `0.6454` / `0.5003` / `0.8279` | `0.7442` / `0.5383` / `0.8848` | `0.7442` / `0.5383` / `0.8848` |
| DIFFERENT person median / p10 / p90 | `0.0612` / `-0.0647` / `0.1908` | `0.0641` / `-0.0591` / `0.1873` | `0.0641` / `-0.0591` / `0.1873` |
| Real people / Identities / Avg cards | `29` / `33` / `1.24` | `29` / `28` / `1.03` | `29` / `29` / `1.03` |
| Wrong merges (identities with >1 person) | `3` | `2` | `1` |

### Clothes Cue (`USE_CLOTHES = False` vs `True` on `P2E_S3_C1`, Stage S11)
| Metric | `USE_CLOTHES = False` | `USE_CLOTHES = True` |
| --- | --- | --- |
| Known recall | `52.3%` (`379/725`) | `52.3%` (`379/725`) |
| Strangers wrongly called Known | `0/663` | `0/663` |
| Cards per real person | `1.03` (`29/29`) | `1.03` (`29/29`) |
| Wrong merges | `1` | `1` |

### Cross-Clip Validation with Frozen Constants (Stage S12)
| Clip | Known recall | Strangers wrongly called Known | Cards per real person | Wrong merges |
| --- | --- | --- | --- | --- |
| `test.mp4` (`P2E_S3_C1`) | `52.3%` (`379/725`) | `0/663` | `1.03` (`29/29`) | `1` |
| `test2.mp4` (`P2E_S4_C1`) | `43.0%` (`322/749`) | `2/602` | `1.14` (`29/28`) | `3` |
| `test_crowd.mp4` (`P2E_S5_C1`) | _Not measured (no `P2E_S5_C1` cropped GT in `P2E.tar.xz`)_ | — | — | — |

## 8. Known Limitations
* **Recall vs. precision trade-off:** Requiring `VOTES_NEEDED = 3` and `GOOD_FACE_PIXELS = 60` cuts false alarms to nearly zero but skips distant or fast-turning faces (`52.3%` recall on `test.mp4`, `43.0%` on `test2.mp4`).
* **Clothes cue scope:** HSV torso matching only helps when an Unknown person returns in the same outfit within `CLOTHES_MEMORY_SECONDS` (`120`s), and can mis-link two strangers wearing similar solid-colored tops.
* **Single-camera CPU prototype:** Runs one camera stream at a time in Flask/OpenCV without GPU acceleration or authentication.
* **RTSP timestamp estimation:** Clip jump timestamps in RTSP mode are estimated from elapsed wall-clock time since `app.py` connected, so starting FFmpeg and `app.py` out of sync shifts jump points slightly.
* **Crowd ground truth unavailable:** `P2E.tar.xz` does not ship person-sorted crops for `P2E_S5_C1`, so `test_crowd.mp4` is verified visually rather than via `--measure`.

## 9. PRD Stage-by-Stage Done-When Checks

| Stage | Done-when check | Status |
| --- | --- | --- |
| **S0–S2** | Models load, YuNet detects faces, SFace matches enrolled `known/` photos | Pass |
| **S3** | Live video draws green Known / red Unknown boxes and logs appearances | Pass |
| **S4** | Threshold sweep on `P2E_S3_C1` (`MATCH_THRESHOLD = 0.45`, `0.12%` stranger FP) | Pass |
| **S5–S6** | SQLite persistence (`data/app.db`), `--reset`, Flask UI with gallery and click-to-jump | Pass |
| **S7–S8** | RTSP MediaMTX + FFmpeg loop with TCP transport and threaded reader (`0` drops) | Pass |
| **S9** | End-to-end live verification and clickable appearance playback | Pass |
| **S10a–c** | `--measure`, face quality + IoU tracking + 3-vote averaging + multi-look Unknowns | Pass |
| **S11** | HSV torso clothes cue + `USE_CLOTHES` toggle verified against `P2E_S3_C1` | Pass |
| **S12** | Frozen-constant validation on `test.mp4` and `test2.mp4` (`test_crowd.mp4` built) | Pass |
| **S13** | Code cleanup (`<= 20` lines/fn, docstrings, grouped constants) and full `README.md` | Pass |
