import time
import cv2

# Where to read video frames from (a file path now, an RTSP address in stage S7).
VIDEO_SOURCE = "test.mp4"

# The video clip file used for playback (same as VIDEO_SOURCE until stage S7).
CLIP_FILE = "test.mp4"

# How often (in seconds) to recalculate and print the frames-per-second speed.
FPS_REPORT_SECONDS = 1.0

# Title shown at the top of the OpenCV video window.
WINDOW_NAME = "CCTV Face Prototype"

# Text color for the FPS overlay in BGR order (OpenCV uses Blue-Green-Red, not RGB).
FPS_TEXT_COLOR = (0, 255, 0)


def open_video(source):
    """Open the video source or stop with a clear message if it fails."""
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        print(f"Error: could not open video '{source}'.")
        print("Make sure test.mp4 is inside your project folder.")
        raise SystemExit(1)
    return capture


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


def play_video(source):
    """Play the video in a window and show and print the frames per second."""
    capture = open_video(source)
    frame_count = 0
    window_start_time = time.time()
    frames_per_second = 0.0

    print(f"Playing '{source}'. Press 'q' in the video window to quit.")

    while True:
        read_ok, frame = capture.read()
        if not read_ok:
            print("Reached the end of the video.")
            break

        frame_count = frame_count + 1
        elapsed_seconds = time.time() - window_start_time
        # Update FPS once per second so the number stays steady and easy to read.
        if elapsed_seconds >= FPS_REPORT_SECONDS:
            frames_per_second = frame_count / elapsed_seconds
            print(f"FPS: {frames_per_second:.1f}")
            frame_count = 0
            window_start_time = time.time()

        draw_fps(frame, frames_per_second)
        cv2.imshow(WINDOW_NAME, frame)

        # waitKey(1) lets OpenCV refresh the window and checks if 'q' was pressed.
        # & 0xFF keeps only the last 8 bits so the key check works across operating systems.
        key_pressed = cv2.waitKey(1) & 0xFF
        if key_pressed == ord("q"):
            break

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    play_video(VIDEO_SOURCE)
