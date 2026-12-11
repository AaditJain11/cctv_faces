# CCTV Face Detection and Recognition Prototype

A small, beginner-friendly Python program that watches a video like a CCTV camera, detects faces, labels them as **Known** (with their name) or **Unknown**, and keeps a clickable gallery of appearances.

## 1. Requirements

* **Python 3.10 or newer** ([python.org](https://www.python.org/))
* **ffmpeg** ([ffmpeg.org](https://ffmpeg.org/)) — used to build `test.mp4` and stream the fake camera
* **MediaMTX** — single binary RTSP server for the fake camera (needed in Stage S7)

## 2. Install Python packages

From inside the `cctv-faces/` folder, run:

```
pip install -r requirements.txt
```

## 3. Check your setup (Stage S0)

Run this command to confirm Python can import OpenCV, NumPy, and Flask and print the OpenCV version:

```
python3 -c "import cv2, numpy, flask; print('OpenCV:', cv2.__version__)"
```

*(On Windows, use `python` instead of `python3`.)*

## 4. Download the two models

Download both `.onnx` model files from the OpenCV Zoo and place them in the `models/` folder:

1. **YuNet (face detection, ~338 KB):** [OpenCV Zoo — YuNet](https://github.com/opencv/opencv_zoo/tree/master/models/face_detection_yunet)
2. **SFace (face recognition, ~36.9 MB):** [OpenCV Zoo — SFace](https://github.com/opencv/opencv_zoo/tree/master/models/face_recognition_sface)

Keep the exact filenames you downloaded handy—we will set them as constants at the top of `app.py` when we wire up face detection and recognition.

## 5. Download the test dataset (ChokePoint)

We use the public **ChokePoint** dataset (credit: Wong et al., 2011):

* Dataset info and licence: [ChokePoint dataset page](https://arma.sourceforge.net/chokepoint)
* Files: [ChokePoint on Zenodo](https://zenodo.org/records/815657)

Read the licence on the dataset page first. Because the full dataset is ~11.7 GB, download only a few **Portal 2** files one at a time:

* **Enrolment (`known/`):** Pick 15 people from Portal 2 and place 3 photos per person from early clips (`S1`, `S2`) into `known/<name>/` (for example, `known/Person1/1.jpg`, `2.jpg`, `3.jpg`). Never use a test frame as an enrolment photo.
* **Test clip (`test.mp4`):** Use later clips (`S3`, `S4`, and crowded `S5`). Check the dataset's README for the exact frame filename pattern, then build `test.mp4` with `ffmpeg`:

```
ffmpeg -framerate 30 -i <frame pattern> -c:v libx264 -g 30 -pix_fmt yuv420p test.mp4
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
  known/            one folder per enrolled person (3 photos each)
  models/           the two .onnx model files (YuNet and SFace)
  test.mp4          your test clip (added by you)
  data/             created while running: app.db, faces/, frames/
```

## 7. Fake camera (Windows, Stage S7)

1. **Start MediaMTX** in Terminal 1 (download the Windows zip from MediaMTX releases and run `mediamtx.exe`):

```powershell
.\mediamtx.exe
```

2. **Publish `test.mp4` in a loop** in Terminal 2:

```powershell
ffmpeg -re -stream_loop -1 -i test.mp4 -c copy -f rtsp -rtsp_transport tcp rtsp://localhost:8554/cam1
```

3. **Check in VLC first (optional):** Open VLC → **Media → Open Network Stream** → enter `rtsp://localhost:8554/cam1` and confirm it plays smoothly.

4. **Start `app.py` within ~2 seconds of starting the `ffmpeg` publisher** in Terminal 3:

```powershell
python app.py
```

Because RTSP mode calculates clip time from when `app.py` starts reading the stream, starting the publisher and `app.py` together keeps timestamps aligned (jumps can still be off by a couple of seconds, which is why the web player starts 3 seconds early).

5. **Switch back to file mode:** Change `VIDEO_SOURCE` at the top of `app.py` back to `"test.mp4"`.