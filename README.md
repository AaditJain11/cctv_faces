# CCTV Face Detection and Recognition Prototype

A small, beginner-friendly Python program that watches a video like a CCTV camera, detects faces, labels them as **Known** (with their name) or **Unknown**, and keeps a clickable gallery of appearances.

## 1. Requirements

* **Python 3.10 or newer** ([python.org](https://www.python.org/))
* **ffmpeg** ([ffmpeg.org](https://ffmpeg.org/)) — used to build `test.mp4` and stream the fake camera
* **MediaMTX** ([releases](https://github.com/bluenviron/mediamtx/releases)) — single-binary RTSP server for the fake camera

## 2. Install Python packages

From inside the `cctv-faces/` folder, run:

```powershell
pip install -r requirements.txt
```

## 3. Check your setup

Run this command to confirm Python can import OpenCV, NumPy, and Flask:

```powershell
python -c "import cv2, numpy, flask; print('OpenCV:', cv2.__version__)"
```

## 4. Download the two models

Download both `.onnx` model files from the OpenCV Zoo and place them in `models/`:

1. **YuNet (face detection):** `face_detection_yunet_2026may.onnx` from [OpenCV Zoo — YuNet](https://github.com/opencv/opencv_zoo/tree/master/models/face_detection_yunet)
2. **SFace (face recognition):** `face_recognition_sface_2021dec.onnx` from [OpenCV Zoo — SFace](https://github.com/opencv/opencv_zoo/tree/master/models/face_recognition_sface)

## 5. Prepare the test dataset (ChokePoint)

We use the public **ChokePoint** dataset (credit: Wong et al., 2011):

* Dataset info and licence: [ChokePoint dataset page](https://arma.sourceforge.net/chokepoint)
* Files: [ChokePoint on Zenodo](https://zenodo.org/records/815657)

Download only the **Portal 2** files you need:

* **Enrolment (`known/`):** Pick 15 people from Portal 2 and place 3 `.jpg` photos per person from early clips (`S1`, `S2`) into `known/<name>/` (for example, `known/0001/1.jpg`, `2.jpg`, `3.jpg`). Never use a test frame as an enrolment photo.
* **Test clip (`test.mp4`):** Build `test.mp4` from later clips (`S3`, `S4`, or crowded `S5`) using Baseline H.264 with zero B-frames and a keyframe every second (`-g 30`) so both RTSP and browser seeking work cleanly:

```powershell
ffmpeg -framerate 30 -i <frame pattern> -c:v libx264 -profile:v baseline -g 30 -bf 0 -pix_fmt yuv420p test.mp4
```

## 6. Folder layout

```
cctv-faces/
  app.py            settings, video loop, and Flask web routes
  faces.py          face detection and SFace fingerprints
  db.py             SQLite storage for people, fingerprints, and appearances
  index.html        single-page web UI
  requirements.txt  Python libraries (opencv-python, numpy, flask)
  README.md         setup and run instructions
  known/            one folder per enrolled person (3 photos each, kept on --reset)
  models/           the two .onnx model files (YuNet and SFace)
  test.mp4          your test clip (added by you)
  data/             created while running: app.db, faces/, frames/
```

## 7. Run with the fake RTSP camera (Windows)

1. **Start MediaMTX** in Terminal 1 (forcing TCP and a larger buffer so brief CPU spikes never drop frames):

```powershell
cd D:\mediamtx
$env:MTX_RTSPTRANSPORTS = "tcp"
$env:MTX_WRITEQUEUESIZE = "4096"
.\mediamtx.exe
```

2. **Publish `test.mp4` in a loop** in Terminal 2:

```powershell
cd D:\cctv-faces
ffmpeg -re -stream_loop -1 -i test.mp4 -c copy -f rtsp -rtsp_transport tcp rtsp://localhost:8554/cam1
```

3. **Check in VLC first (optional):** Open VLC → **Media → Open Network Stream** → enter `rtsp://localhost:8554/cam1`.

4. **Start `app.py` within ~2 seconds of starting Terminal 2** in Terminal 3:

```powershell
cd D:\cctv-faces
python app.py
```

5. Open **`http://127.0.0.1:5000`** in Chrome or Edge.

Because RTSP mode calculates clip time from when `app.py` starts reading the stream, starting the publisher and `app.py` together keeps timestamps aligned (jumps can still be off by a couple of seconds, which is why the web player starts 3 seconds early).

### Useful options
* **Reset the database and `data/`** (keeps `known/`): `python app.py --reset`
* **Measure duplicate-identity metrics on ChokePoint ground truth:** `python app.py --measure`
* **Switch back to file mode:** Change `VIDEO_SOURCE` at the top of `app.py` to `"test.mp4"` and run `python app.py`.

## 8. Speed-ups & FPS table

| Step | Change | Why it helps | Measured FPS |
| --- | --- | --- | --- |
| 0 | Baseline: every frame at full `800x600` size | Starting number to beat | ~8–16 FPS (with RTSP drops) |
| 1 | Shrink frames (`DETECTION_SCALE = 0.5`) before detecting | Fewer pixels for YuNet | Included below |
| 2 | Detect only every 3rd frame (`ANALYSE_EVERY_N_FRAMES = 3`) | 2 of 3 frames reuse boxes | Included below |
| 3 | Read frames in a separate thread (`read_frames_loop`) | RTSP buffer never lags behind | Included below |
| 4 | Reuse nearby face labels (`REUSE_LABEL_MAX_PIXELS = 25`) | Skips SFace on steady faces | **~15–18 FPS active / ~30 FPS idle** (0 RTSP drops) |

## 9. Duplicate-identity measurement (Before vs. S10b vs. S10c)

Measured with `python app.py --measure` on ChokePoint `P2E_S3_C1` (`1,388` single-person ground-truth faces across `P2E_S3_C1.1` and `P2E_S3_C1.2`):

| Metric | Before (S10a) | After S10b (`720/1388` decided) | After S10c (`720/1388` decided) |
| --- | --- | --- | --- |
| Known recall (S4 baseline: `904/950` = `95.2%`) | `95.2%` | `52.3%` (`379/725`, stranger FP `0/663`) | `52.3%` (`379/725`, stranger FP `0/663`) |
| SAME real person — count / min / p10 / median / p90 / max | `33393` / `0.0030` / `0.5003` / `0.6454` / `0.8279` / `1.0000` | `9200` / `0.0030` / `0.5383` / `0.7442` / `0.8848` / `1.0000` | `9200` / `0.0030` / `0.5383` / `0.7442` / `0.8848` / `1.0000` |
| DIFFERENT real people — count / min / p10 / median / p90 / max | `929185` / `-0.4115` / `-0.0647` / `0.0612` / `0.1908` / `0.8067` | `249640` / `-0.3586` / `-0.0591` / `0.0641` / `0.1873` / `0.8067` | `249640` / `-0.3586` / `-0.0591` / `0.0641` / `0.1873` / `0.8067` |
| Real people / Identities (cards) / Avg cards per real person | `29` / `33` / `1.24` | `29` / `28` / `1.03` | `29` / `29` / `1.03` |
| Wrong merges (identities with >1 real person) | `3` | `2` | `1` |
| Known DB check (expected 15, 0 duplicate names) | `PASS` (`15` / `15`) | `FAIL` right after `--reset` | `FAIL` right after `--reset` |

## 10. Stage S11: Clothes colour cue (`USE_CLOTHES = False` vs. `True`)

| Metric | `USE_CLOTHES = False` | `USE_CLOTHES = True` |
| --- | --- | --- |
| Cards per real person (`Real people / Identities / Avg`) | `29` / `29` / `1.03` | `29` / `29` / `1.03` |
| Wrong merges (identities with >1 real person) | `1` | `1` |
| Known recall | `52.3%` (`379/725`) | `52.3%` (`379/725`) |
| Strangers wrongly called Known | `0/663` | `0/663` |

## 11. Stage S12: Validation across clips (`USE_CLOTHES = True`, frozen constants)

Run `python app.py --measure test.mp4`, `python app.py --measure test2.mp4`, and `python app.py --measure test_crowd.mp4` (or change `CLIP_FILE` at the top of `app.py`):

| Clip | Known recall | Strangers wrongly called Known | Cards per real person | Wrong merges |
| --- | --- | --- | --- | --- |
| `test.mp4` (`P2E_S3_C1`) | `52.3%` (`379/725`) | `0/663` | `1.03` (`29/29`) | `1` |
| `test2.mp4` (`P2E_S4_C1`) | _Run `python app.py --measure test2.mp4`_ | _Run `python app.py --measure test2.mp4`_ | _Run `python app.py --measure test2.mp4`_ | _Run `python app.py --measure test2.mp4`_ |
| `test_crowd.mp4` (`P2E_S5_C1`) | _Run `python app.py --measure test_crowd.mp4`_ | _Run `python app.py --measure test_crowd.mp4`_ | _Run `python app.py --measure test_crowd.mp4`_ | _Run `python app.py --measure test_crowd.mp4`_ |
