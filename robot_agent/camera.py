"""Standalone local Mac preview. No chat configuration or profile is loaded."""

import argparse
import hashlib
import sys
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path

from robot_agent.tracking import Box, FaceTracker

_WINDOW = "robot-agent | Local camera"
_MODEL = Path(".vision-models/face_detection_yunet_2023mar.onnx")
_DIGEST = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
_SETUP = "Run bash scripts/setup-camera.sh from the repository root."
_LIMIT = 640
_MAX_FPS = 15
_FOCUS = (111, 235, 80)
_OTHER = (195, 195, 195)
_DARK = (30, 25, 22)


class PreviewError(RuntimeError):
    """An actionable preview failure."""


def verify_model(path: Path, expected: str, name: str) -> None:
    try:
        with path.open("rb") as model:
            digest = hashlib.file_digest(model, "sha256").hexdigest()
    except OSError as exc:
        raise PreviewError(f"Cannot read the {name} model. {_SETUP}") from exc
    if digest != expected:
        raise PreviewError(f"Unexpected {name} model checksum. {_SETUP}")


def load_detector(cv, path: Path = _MODEL):
    verify_model(path, _DIGEST, "YuNet")
    return cv.FaceDetectorYN.create(str(path), "", (320, 320), 0.8)


def resize_frame(cv, frame):
    height, width = frame.shape[:2]
    scale = _LIMIT / max(width, height)
    if scale < 1:
        size = (round(width * scale), round(height * scale))
        frame = cv.resize(frame, size, interpolation=cv.INTER_AREA)
    return frame


def _detect(detector, frame) -> list[Box]:
    height, width = frame.shape[:2]
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None:
        return []
    return [(int(x), int(y), int(w), int(h)) for x, y, w, h, *_ in faces]


def _draw(cv, frame, tracker, visible, fps):
    for key, (x, y, w, h) in visible.items():
        color = _FOCUS if key == tracker.focus_id else _OTHER
        cv.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        label = f"#{key}"
        pos = (max(2, x), max(18, y - 6))
        cv.putText(frame, label, pos, cv.FONT_HERSHEY_SIMPLEX, 0.55, _DARK, 3)
        cv.putText(frame, label, pos, cv.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    view = cv.copyMakeBorder(frame, 34, 30, 0, 0, cv.BORDER_CONSTANT, value=_DARK)
    status = f"{tracker.status}   |   Faces {len(visible)}   |   {fps:.1f} FPS"
    font = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(view, status, (10, 23), font, 0.55, _FOCUS, 1, cv.LINE_AA)
    hint = "R  Reset     Q / Esc  Quit"
    cv.putText(view, hint, (10, view.shape[0] - 9), font, 0.5, _OTHER, 1, cv.LINE_AA)
    cv.imshow(_WINDOW, view)


def _preview(cv, camera, detector):
    tracker = FaceTracker()
    times = deque(maxlen=_MAX_FPS + 1)
    while True:
        ok, frame = camera.read()
        if not ok or frame is None or not frame.size:
            raise PreviewError("Camera frame unavailable. Check access and reconnect.")
        now = time.monotonic()
        # Drain capture between updates. Never queue images for later inference.
        if not times or now - times[-1] >= 1 / _MAX_FPS:
            times.append(now)
            fps = (len(times) - 1) / (now - times[0]) if len(times) > 1 else 0
            frame = cv.flip(resize_frame(cv, frame), 1)
            visible = tracker.update(_detect(detector, frame), now)
            _draw(cv, frame, tracker, visible, fps)
        key = cv.waitKey(1) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            return
        if cv.getWindowProperty(_WINDOW, cv.WND_PROP_VISIBLE) < 1:
            return
        if key in (ord("r"), ord("R")):
            tracker.reset()


@contextmanager
def camera_stream(cv, index: int):
    camera = cv.VideoCapture(index)
    try:
        if not camera.isOpened():
            raise PreviewError(
                f"Cannot open camera {index}. Check macOS System Settings > "
                "Privacy & Security > Camera, close other apps or try --camera 1."
            )
        try:
            yield camera
        finally:
            cv.destroyAllWindows()
    finally:
        camera.release()


def run(cv, index: int) -> None:
    detector = load_detector(cv)
    with camera_stream(cv, index) as camera:
        _preview(cv, camera, detector)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="index (default 0)")
    args = parser.parse_args(argv)
    if args.camera < 0:
        parser.error("--camera must be zero or greater")
    try:
        import cv2
    except (ImportError, OSError):
        sys.stderr.write(f"OpenCV unavailable. {_SETUP}\n")
        return 1
    try:
        run(cv2, args.camera)
    except KeyboardInterrupt:
        return 0
    except PreviewError as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except cv2.error as exc:
        sys.stderr.write(f"OpenCV preview failed. Check camera and display. {exc}\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
