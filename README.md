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
  data/             live-mode database (app.db), crops (faces/, clothes/), frames (frames/)
  data_upload/      upload-mode database (app.db), converted clip (current.mp4), crops, frames
```

## 4. How to Run

### Launcher Mode (Default)
Run with no flags to open the two-option mode selector (**RTSP / Live Mode** or **Upload Mode**) in the browser, with a **Switch Mode** button to change modes anytime:

```powershell
cd D:\cctv-faces
python app.py
```

Open **`http://127.0.0.1:5000`** in Chrome or Edge. You can also jump straight into either mode from the CLI with `--live` or `--upload`.

### Upload Mode (`--upload`)
Upload a recorded video file from the browser, convert it for playback, and browse Known/Unknown cards with `mm:ss` visit jump:

```powershell
cd D:\cctv-faces
python app.py --upload
```

Open **`http://127.0.0.1:5000`** in Chrome or Edge, then drag and drop a clip (or click **Choose video**).

### Live File Mode (`--live`)
Set `VIDEO_SOURCE = CLIP_FILE` at the top of `app.py`, then run:

```powershell
cd D:\cctv-faces
python app.py --live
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

3. **Terminal 3 (Start `app.py --live` within ~2 seconds of Terminal 2):**
```powershell
cd D:\cctv-faces
python app.py --live
```

Open **`http://127.0.0.1:5000`** in Chrome or Edge.

### Interactive Enrolment (New Datasets)
1. Start with an empty folder (e.g. `python app.py --known known_new`) or your existing `known/`.
2. On the first run, every detected person is saved as **Unknown** (`Unknown 1`, `Unknown 2`, ...).
3. Click any Unknown card in the gallery, type their name, and click **Save as Known**—up to `3` padded face crops are saved into `<known_folder>/<name>/` (and live mode updates immediately).
4. On every later upload or stream, those named people are automatically recognized as **Known**, while everyone else remains **Unknown**. Click any Known card and choose **Remove from Known** to delete them.

### Reset & Measurement
* **Show CLI usage:** `python app.py --help`
* **Use a separate Known folder:** `python app.py --known known_new`
* **Reset `data/` and `data_upload/` databases and saved images (keeps `known/`):** `python app.py --reset`
* **Measure crowd/eye-GT metrics on ChokePoint:** `python app.py --measure --clip test.mp4` (or `--clip test_crowd.mp4`, `--clip test2.mp4`)
* **Profile per-stage CPU milliseconds:** `python app.py --profile --clip test.mp4`

## 5. Constants in `app.py`

| Group | Constant | Default | What it does |
| --- | --- | --- | --- |
| **Video** | `VIDEO_SOURCE` | `"rtsp://localhost:8554/cam1"` | Input RTSP URL or local `.mp4` path |
| | `CLIP_FILE` | `"test.mp4"` | Clip served to browser `/clip` and default `--measure` clip |
| | `KNOWN_FOLDER`, `LIVE_DATA_DIR`, `UPLOAD_DATA_DIR` | `"known"`, `"data"`, `"data_upload"` | Enrolment photos, live output folder, and upload-mode output folder |
| | `DB_PATH`, `FACES_FOLDER`, `FRAMES_FOLDER`, `CLOTHES_FOLDER` | `data/app.db`, `faces`, `frames`, `clothes` | SQLite DB path and saved face, frame, and torso crop directories |
| | `DEFAULT_CLIP_FPS`, `MIN_CLIP_DURATION_SECONDS` | `30.0`, `1.0` | Fallback FPS and minimum loop duration for RTSP wrap |
| | `FPS_REPORT_SECONDS`, `STATS_EVERY_SECONDS`, `READ_WAIT_SECONDS`, `LIVE_STOP_TIMEOUT_SECONDS` | `1.0`, `60`, `0.005`, `2.0` | Console FPS interval, `[HEALTH]` interval, idle wait, and live thread stop timeout |
| **Upload** | `MAX_UPLOAD_MB`, `BYTES_PER_MB`, `ALLOWED_EXTENSIONS` | `500`, `1048576`, `mp4/avi/mov/mkv/webm/m4v` | Upload size limit and allowed video extensions |
| | `UPLOAD_OUTPUT_NAME`, `UPLOAD_PROGRESS_SECONDS`, `UPLOAD_KEYFRAME_SECONDS` | `"current.mp4"`, `1.0`, `1` | Fixed converted clip filename, progress cadence, and keyframe interval |
| | `UPLOAD_VIDEO_CODEC`, `UPLOAD_PIXEL_FORMAT`, `MIN_VIDEO_FPS`, `MAX_VIDEO_FPS` | `"libx264"`, `"yuv420p"`, `1.0`, `120.0` | FFmpeg transcode codec/pixel format and valid source FPS range |
| **Faces** | `DETECTOR_MODEL_PATH`, `RECOGNIZER_MODEL_PATH` | `models/*.onnx` | File paths to YuNet and SFace ONNX models |
| | `DETECT_SCORE`, `MIN_FACE_PIXELS` | `0.85`, `40` | Minimum YuNet score and box width/height to track a face |
| | `GOOD_DETECT_SCORE`, `GOOD_FACE_PIXELS`, `GOOD_NOSE_OFFSET_RATIO` | `0.9`, `60`, `0.25` | Strict gate required for Unknown cards and saved fingerprints |
| | `RELAXED_DETECT_SCORE`, `RELAXED_FACE_PIXELS`, `RELAXED_NOSE_OFFSET_RATIO` | `0.80`, `44`, `0.40` | Relaxed gate usable only for Known-person matching |
| | `FAST_KNOWN_SCORE`, `FAST_KNOWN_MARGIN` | `0.60`, `0.10` | Single-frame high-confidence Known fast-path thresholds |
| | `ENROL_CROP_PADDING_RATIO`, `MAX_PROMOTE_SAMPLES`, `MIN_PADDED_ENROL_PIXELS`, `MAX_KNOWN_NAME_LENGTH` | `0.6`, `3`, `80`, `50` | Padded crop margin, max samples, min pad pixels, and max Known name length |
| | `VOTE_AGREE_MIN`, `REVERIFY_EVERY`, `REVERIFY_MIN`, `REVERIFY_FAILS_NEEDED` | `0.5`, `15`, `0.25`, `2` | Vote agreement gate and periodic re-verification reset thresholds |
| | `CONFIRM_GOOD_FACES`, `MAX_FINGERPRINTS_PER_FRAME` | `5`, `4` | Strict faces to save a new Unknown; per-frame SFace budget |
| | `MATCH_THRESHOLD`, `MATCH_MARGIN` | `0.45`, `0.05` | Minimum cosine score and runner-up margin to call a face Known |
| **Tracking** | `ANALYSE_EVERY_N_FRAMES`, `TRACK_MAX_MISSED_FRAMES` | `3`, `15` | Analyse every Nth frame; raw-frame absence budget (~0.5s at 30 FPS) |
| | `TRACK_IOU_MIN`, `TRACK_MIN_HITS`, `OVERLAP_SKIP_IOU` | `0.3`, `2`, `0.2` | IoU gate, min hits before drawing/deciding, and overlap skip gate |
| | `TRACK_CENTRE_DISTANCE`, `TRACK_SIZE_RATIO_MIN`, `TRACK_SIZE_RATIO_MAX` | `0.75`, `0.6`, `1.6` | Centre-distance and size-ratio fallback when IoU < `TRACK_IOU_MIN` |
| | `KNOWN_VOTES_NEEDED`, `UNKNOWN_VOTES_NEEDED`, `NEW_APPEARANCE_GAP_SECONDS` | `2`, `3`, `5` | Usable/strict votes averaged before deciding; gap before logging a new appearance |
| **Unknown people** | `UNKNOWN_MATCH_THRESHOLD` | `0.42` | Cosine score needed to rejoin an existing Unknown person |
| | `MERGE_EVERY_SECONDS`, `MERGE_THRESHOLD` | `30`, `0.60` | Periodic Unknown gallery cleanup interval and cosine merge gate |
| | `MAX_UNKNOWN_FINGERPRINTS`, `NEW_LOOK_BELOW` | `5`, `0.80` | Max saved face looks per Unknown; adds a new look when best score < 0.80 |
| **Clothes** | `USE_CLOTHES`, `DRAW_TORSO_BOX`, `TORSO_COLOR` | `True`, `False`, `(255, 0, 0)` | Enables HSV clothes matching and optional debug torso rectangle |
| | `MIN_TORSO_PIXELS`, `MAX_CLOTHES_FINGERPRINTS` | `20`, `5` | Minimum torso crop size and max saved outfits per Unknown |
| | `UNKNOWN_WEAK_THRESHOLD`, `CLOTHES_THRESHOLD`, `CLOTHES_MEMORY_SECONDS` | `0.30`, `0.90`, `120` | Weak face gate, required clothes correlation, and time window for clothes re-ID |
| **Web** | `WEB_HOST`, `WEB_PORT`, `STREAM_SLEEP_SECONDS` | `"127.0.0.1"`, `5000`, `0.03` | Flask bind address, port, and MJPEG stream frame interval |
| | `KNOWN_COLOR`, `UNKNOWN_COLOR`, `GREY_COLOR`, `FPS_TEXT_COLOR` | BGR tuples | Box and label colors for Known, Unknown, pending tracks, and FPS |
| | `BOX_THICKNESS`, `LABEL_FONT_SCALE`, `FPS_FONT_SCALE`, `FPS_TEXT_POSITION`, `MIN_LABEL_Y`, `LABEL_Y_OFFSET` | `2`, `0.7`, `0.9`, `(10, 30)`, `20`, `8` | OpenCV overlay drawing sizes and label offsets |
| **Measurement** | `GROUNDTRUTH_XML_DIR`, `CLIP_SEQUENCES`, `MEASURE_FPS`, `EXPECTED_KNOWN_COUNT`, `EYE_DIST_*`, `FALSE_BOXES_PER_FRAMES`, `MS_PER_SECOND` | Paths/Dict, `30.0`, `15`, `20.0/30.0`, `1000.0`, `1000.0` | ChokePoint XML path, clip sequence mapping, and S14a measurement thresholds/scales |

## 6. Speed Table (Stage S8)

| Step | Change | Why it helps | Measured FPS |
| --- | --- | --- | --- |
| 0 | Baseline: every frame at full `800x600` size | Starting point | ~8–16 FPS (with RTSP drops) |
| 1 | *(Historical Stage S8)* Shrink frames (`DETECTION_SCALE = 0.5`) — later removed in S14a/b (R1 replaces with `DETECT_MAX_WIDTH`) | Fewer pixels for YuNet | Included below |
| 2 | Detect only every 3rd frame (`ANALYSE_EVERY_N_FRAMES = 3`) | Reuses boxes on 2 of 3 frames | Included below |
| 3 | Read frames in a separate thread (`read_frames_loop`) | Keeps RTSP buffer clear | Included below |
| 4 | *(Historical Stage S8)* Reuse nearby labels (`REUSE_LABEL_MAX_PIXELS = 25`) — replaced in S10b/S14b by persistent IoU tracking + `REVERIFY_EVERY = 15` | Skips SFace on steady faces | **~15–18 FPS active / ~30 FPS idle** (0 RTSP drops) |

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

### Headline Visit-Level Results (Stage S14c–S14d)
| Clip & Mode | Known visits (ok / wrong / Unk / nd) | Strangers called Known | Median decision | Cards/person | Wrong merges | Speed (`CPU ms/s`, real-time) |
| --- | --- | --- | --- | --- | --- | --- |
| `test.mp4` **Baseline** | `15` / `0` / `0` / `0` | `0/14` (`0.0%`) | `1.63s` | `1.00` (`29/29`) | `0` | `1444 ms/s` (`0.69x`) |
| `test.mp4` **Final** | **`15` / `0` / `0` / `0`** | **`0/14` (`0.0%`)** | **`1.40s`** | **`1.00` (`29/29`)** | **`0`** | **`453 ms/s` (`2.21x`)** |
| `test2.mp4` **Baseline** | `15` / `0` / `0` / `0` | `0/14` (`0.0%`) | `1.47s` | `1.00` (`29/29`) | `0` | `1372 ms/s` (`0.73x`) |
| `test2.mp4` **Final** | **`15` / `0` / `0` / `0`** | **`0/14` (`0.0%`)** | **`0.90s`** | **`1.00` (`26/26`)** | **`0`** | **`488 ms/s` (`2.05x`)** |
| `test3.mp4` (`P2E_S3_C3`) **Final** | **`15` / `0` / `0` / `0`** | **`0/14` (`0.0%`)** | **`0.70s`** | **`1.00` (`15/15`)** | **`0`** | **`383 ms/s` (`2.61x`)** |
| `test_crowd.mp4` **Final** | N/A (no `P2E_S5` XML) | N/A (`21` cards) | N/A | N/A | `0` merges | `508 ms/s` (`1.97x`) |
| `test_crowd3.mp4` **Final** | N/A (3x `test_crowd`) | N/A (`21 -> 22 -> 22`) | N/A | N/A | `0` merges | `663 ms/s` (`1.51x`) |

### Secondary Per-Face & Tracking Details
Faces in the first part of every visit, and faces that fail the quality gates, count as "not decided" (median `1.4s`). Baseline was measured on every frame and final on every 3rd frame, so raw counts differ while percentages compare directly.

| Clip & Mode | Recall (`<20` / `20–30` / `>=30`) | False / 1k (analysed / video) | Gates (strict / usable) | All GT Known faces (ok / wrong / Unk / nd) | Strangers Known faces | Mixed / Stuck (GT / non-GT) | Detect / fp ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `test.mp4` **Baseline** | `20.0%` / `97.0%` / `99.8%` | `58.3` / `58.3` | `44.5%` / `81.1%` | `34.6%` (`399/1153`, `0`, `0`, `754`) | `0/1081` (`0.0%`) | `0/53` / `0/29` (`0.0%`) / `24/24` | `47.5` / `0.6 ms` |
| `test.mp4` **Final** | `19.7%` / `96.0%` / `99.3%` | `40.7` / `13.6` | `45.1%` / `81.7%` | `63.0%` (`243/386`, `0`, `0`, `143`) | `0/364` (`0.0%`) | `0/49` / `0/29` (`0.0%`) / `17/20` | `41.6` / `3.6 ms` |
| `test2.mp4` **Baseline** | `29.2%` / `95.1%` / `98.7%` | `14.9` / `14.9` | `47.0%` / `86.9%` | `36.6%` (`365/998`, `0`, `0`, `633`) | `0/966` (`0.0%`) | `0/30` / `0/29` (`0.0%`) / `1/1` | `45.2` / `0.6 ms` |
| `test2.mp4` **Final** | `28.5%` / `96.1%` / `98.5%` | `15.8` / `5.3` | `47.8%` / `86.5%` | `71.2%` (`237/333`, `0`, `0`, `96`) | `0/319` (`0.0%`) | `0/29` / `3/29` (`10.3%`) / `0/0` | `45.4` / `3.4 ms` |
| `test3.mp4` (`C3`) **Final** | `58.1%` / `96.9%` / `0/0` | `10.2` / `3.4` | `1.2%` / `59.1%` | `37.8%` (`71/188`, `0`, `0`, `117`) | `0/157` (`0.0%`) | `0/28` / `13/28` (`46.4%`) / `0/0` | `37.0` / `1.3 ms` |
| `test_crowd.mp4` **Final** | N/A | N/A | `39.7%` / `84.9%` | N/A | N/A | N/A / `2/24` (`8.3%`) | `35.6` / `15.2 ms` |
| `test_crowd3.mp4` **Final** | N/A | N/A | `40.2%` / `85.0%` | N/A | N/A | N/A / `4/72` (`5.6%`) | `46.5` / `19.8 ms` |

### `CONFIRM_GOOD_FACES` Sweep & Undecided Strangers (Stage S14d)
* **`test2.mp4` undecided strangers (`confirm=5`)**: `0018` (`16` hits, `3` strict, `137 px`, `0.92` score, `0.03` nose offset), `0029` (`18` hits, `2` strict, `181 px`, `0.92`, `0.32`), and `0026` (`4` hits, `2` strict, `120 px`, `0.92`, `0.02`). Per-frame checks showed `0` drops from `OVERLAP_SKIP_IOU` or `MAX_FINGERPRINTS_PER_FRAME`; `0018`/`0029` were held back by detector score, pixel size, and pose, while `0026` only appeared for 4 analysed frames (`1` rejected by `VOTE_AGREE_MIN`).
* **`CONFIRM_GOOD_FACES` sweep (`5` / `4` / `3`)**: `test.mp4` stayed at `29/29` cards (`1.00` cards/person, `0` wrong merges, `0` strangers called Known; median decision `1.40s` -> `1.30s` -> `1.20s`). `test2.mp4` stayed at `0` wrong merges and `0` strangers called Known, gaining `0018` at `confirm=3` (`26/26` -> `26/26` -> `27/27`, stranger visits decided `11/14` -> `11/14` -> `12/14`). On `test_crowd.mp4`, total cards went `21` (`9` Unknown) at `confirm=5` to `23` (`11` Unknown) at `confirm=4` and `3`, with `0` merges.

### 10-Minute RTSP Live Health Check (Stage S14d)
Streamed `test_crowd3.mp4` (`80.6s`, 3x `P2E_S5_C1.1`) in a continuous `-re -stream_loop -1` loop over MediaMTX TCP (`rtsp://localhost:8554/cam1`) into `python app.py` after `--reset` (`STATS_EVERY_SECONDS = 60`). Lag stayed flat (`0.03s–0.31s`), active tracks stayed bounded (`0–5`), cards settled at `23` (`12` Known + `11` Unknown, `0` merges), and `0` RTSP disconnects occurred across `601s`.

| Elapsed | Analysed FPS | Lag | Cards | Active tracks |
| --- | --- | --- | --- | --- |
| `60s` | `14.1` | `0.31s` | `21` | `4` |
| `120s` | `15.3` | `0.08s` | `21` | `0` |
| `181s` | `13.5` | `0.24s` | `21` | `2` |
| `241s` | `14.8` | `0.17s` | `21` | `2` |
| `301s` | `15.7` | `0.03s` | `22` | `3` |
| `361s` | `16.4` | `0.10s` | `22` | `0` |
| `421s` | `16.5` | `0.04s` | `22` | `1` |
| `481s` | `12.6` | `0.07s` | `23` | `4` |
| `541s` | `14.9` | `0.06s` | `23` | `5` |
| `601s` | `14.9` | `0.03s` | `23` | `1` |

#### What Is and Is Not Verified
* **Verified**: Visit-level Known/stranger accuracy (`15/15` Known visits, `0` stranger false positives, `0` wrong merges) and `1.51x–2.61x` real-time CPU speed on `test.mp4`, `test2.mp4`, `test3.mp4` (`P2E_S3_C3`), `test_crowd.mp4`, and 3-pass `test_crowd3.mp4` (`21 -> 22 -> 22` cards, `0` merges), the `CONFIRM_GOOD_FACES` (`5/4/3`) sweep, and the 10-minute RTSP `[HEALTH]` loop on `test_crowd3.mp4` (`0.03s–0.31s` lag, `0–5` tracks, `21 -> 23` cards, `0` disconnects).
* **Not verified yet**: Leaving camera `C3` (`test4.mp4` — `P2L_S3_C3` / `P2L_S4_C3` not yet downloaded). Also note that on `P2E_S3_C3` (`test3.mp4`), faces top out at `52–62 px` (`0/0` with eye distance `>= 30 px`), so Known visits still hit `15/15` via the usable gate (`44 px`) while all `14` stranger visits stayed undecided (`< GOOD_FACE_PIXELS = 60`).

### Cross-Clip Validation with Frozen Constants (Stage S12)
| Clip | Known recall | Strangers wrongly called Known | Cards per real person | Wrong merges |
| --- | --- | --- | --- | --- |
| `test.mp4` (`P2E_S3_C1`) | `52.3%` (`379/725`) | `0/663` | `1.03` (`29/29`) | `1` |
| `test2.mp4` (`P2E_S4_C1`) | `43.0%` (`322/749`) | `2/602` | `1.14` (`29/28`) | `3` |
| `test_crowd.mp4` (`P2E_S5_C1`) | _Not measured (no `P2E_S5_C1` cropped GT in `P2E.tar.xz`)_ | — | — | — |

## 8. Known Limitations
* **Recall vs. precision trade-off:** Requiring `KNOWN_VOTES_NEEDED = 2` / `UNKNOWN_VOTES_NEEDED = 3` (`CONFIRM_GOOD_FACES = 5`) and `GOOD_FACE_PIXELS = 60` cuts false alarms to nearly zero but skips distant or fast-turning faces (`52.3%` recall on `test.mp4`, `43.0%` on `test2.mp4`).
* **Clothes cue scope:** HSV torso matching only helps when an Unknown person returns in the same outfit within `CLOTHES_MEMORY_SECONDS` (`120`s), and can mis-link two strangers wearing similar solid-colored tops.
* **Single-camera CPU prototype:** Runs one camera stream at a time in Flask/OpenCV without GPU acceleration or authentication.
* **RTSP timestamp estimation:** Clip jump timestamps in RTSP mode are estimated from elapsed wall-clock time since `app.py` connected, so starting FFmpeg and `app.py` out of sync shifts jump points slightly.
* **Crowd ground truth unavailable:** ChokePoint's `groundtruth.tar.xz` and `P2E.tar.xz` only cover `S1`–`S4`, so `test_crowd.mp4` (`P2E_S5_C1.1`) reports GT-free metrics (**c**, **g**, **h**, and card count) in `--measure`.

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
| **S14a** | Eye-position XML `--measure --clip` baseline on `test.mp4` and `test_crowd.mp4` | Pass |
| **S14b** | Two-gate voting, velocity/greedy tracking, confirmation, and Unknown gallery cleanup | Pass |
| **S14c** | Consistent all-GT-face definitions, `--baseline`, `test2.mp4` frozen check, and `--review` | Pass |
| **S14d** | Off-angle `test3.mp4`, 3-pass `test_crowd3.mp4`, `confirm` sweep, and 10-min RTSP `[HEALTH]` check | Pass |
| **U1** | `--live` / `--upload` CLI modes, `data_upload/`, `process_video_file`, clothes crops, `/api/upload` & `/api/status` | Pass |
| **U2** | Single-page upload UI in `index.html` (XHR progress, live status/gallery, filters, `mm:ss` jump, error states) | Pass |

## 10. Running 24/7 on Windows (Task Scheduler)
To auto-start live mode on boot and restart cleanly after crashes:
1. Open **Task Scheduler** -> **Create Task...**
2. **General**: name it `CCTV-Faces-Live`, select **Run whether user is logged on or not** (or run under your user account so the local `D:\` drive and OpenCV/FFmpeg environment stay accessible).
3. **Triggers**: **New...** -> **At startup**.
4. **Actions**: **New...** -> **Start a program**:
   - **Program/script**: your Python executable (e.g., `C:\Users\aadit\AppData\Local\Python\bin\python.exe`)
   - **Add arguments**: `app.py --live`
   - **Start in**: `D:\cctv-faces`
5. **Settings**: check **If the task fails, restart every: 1 minute** (with `Restart up to: 999 times`), and uncheck **Stop the task if it runs longer than 3 days**.

CLI alternative (run from an elevated Command Prompt):
```bat
schtasks /create /tn "CCTV-Faces-Live" /tr "cmd /c cd /d D:\cctv-faces && C:\Users\aadit\AppData\Local\Python\bin\python.exe app.py --live" /sc ONSTART /f
```

Runtime health and logs:
- Rotating logs: `data/app.log` (`5 MB` max, `3` backups)
- Health JSON endpoint: `GET http://127.0.0.1:5000/api/health`
- Retention policy (`app.py`): deletes Unknown data older than `RETENTION_DAYS = 7` and oldest Unknown cards/frames once `data/` reaches `DATA_LIMIT_GB = 20.0`, while always preserving Known people.
