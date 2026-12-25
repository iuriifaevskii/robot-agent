"""Bounded one-person captures using the same local pipeline as evaluation."""

import time

from robot_agent.camera import PreviewError, camera_stream
from robot_agent.faces import SAMPLES, FaceModel, Vector, reference
from robot_agent.tracking import FaceTracker

_WINDOW = "robot-agent | Local face check"
_TIMEOUT = 30
_INTERVAL = 0.20


def _show(cv, image, box, hint):
    view = cv.flip(image, 1)
    if box is not None:
        x, y, w, h = box
        x = view.shape[1] - x - w
        cv.rectangle(view, (x, y), (x + w, y + h), (111, 235, 80), 2)
    view = cv.copyMakeBorder(view, 42, 0, 0, 0, cv.BORDER_CONSTANT, value=(30, 25, 22))
    font = cv.FONT_HERSHEY_SIMPLEX
    cv.putText(view, hint, (8, 27), font, 0.53, (240, 240, 240), 1, cv.LINE_AA)
    cv.imshow(_WINDOW, view)
    return _poll(cv)


def _poll(cv):
    key = cv.waitKey(1) & 0xFF
    if key in (27, ord("q"), ord("Q")):
        raise PreviewError("Capture cancelled.")
    if cv.getWindowProperty(_WINDOW, cv.WND_PROP_VISIBLE) < 1:
        raise PreviewError("Capture cancelled.")
    return key


def _observe(camera, model, tracker):
    ok, frame = camera.read()
    if not ok or frame is None or not frame.size:
        raise PreviewError("Camera frame unavailable.")
    image, rows = model.observe(frame)
    if len(rows) > 1:
        raise PreviewError("Multiple faces. Please retry with one person.")
    boxes = [tuple(map(int, row[:4])) for row in rows]
    visible = tracker.update(boxes, time.monotonic())
    if tracker.focus_id not in visible:
        return image, None, None
    return image, visible[tracker.focus_id], rows[0]


def _finished(cv, samples, deadline):
    reference(samples)
    _poll(cv)
    if time.monotonic() >= deadline:
        raise PreviewError("Capture timed out. Please retry.")
    return samples


def capture(cv, index: int, *, enroll: bool) -> list[Vector]:
    model = FaceModel(cv)
    tracker = FaceTracker()
    samples = []
    deadline = time.monotonic() + _TIMEOUT
    next_sample = 0.0
    with camera_stream(cv, index) as camera:
        while time.monotonic() < deadline:
            image, box, row = _observe(camera, model, tracker)
            now = time.monotonic()
            if now >= deadline:
                break
            if samples and row is None:
                raise PreviewError("Lost the selected face. Please retry.")
            ready = row is not None and not samples and enroll
            hint = "Space to enroll" if ready else "Look at the camera in good light"
            if samples:
                hint = f"Hold still    {len(samples)} / {SAMPLES}"
            key = _show(cv, image, box, f"{hint}    |    Q to cancel")
            if row is None or now < next_sample or (ready and key != 32):
                continue
            vector = model.feature(image, row)
            if vector is None:
                raise PreviewError("Move closer in good light and hold still. Retry.")
            samples.append(vector)
            next_sample = now + _INTERVAL
            if len(samples) == SAMPLES:
                return _finished(cv, samples, deadline)
    raise PreviewError("Capture timed out. Please retry with one face in view.")
