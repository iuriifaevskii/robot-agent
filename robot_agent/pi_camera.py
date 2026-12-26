"""Read unmirrored Raspberry Pi camera frames from rpicam-vid in memory."""

import subprocess
from contextlib import suppress
from select import select
from threading import Condition, Event, Thread
from time import monotonic

from robot_agent.camera import PreviewError

# Aligned, planar I420 from the ISP. No JPEG encoding or preview on the Pi.
_WIDTH, _HEIGHT = 640, 480
_FRAME_BYTES = _WIDTH * _HEIGHT * 3 // 2
_START_SECONDS = 3.0
_FRAME_SECONDS = 0.4
_POLL = 0.04
_STOP_SECONDS = 0.15


def _launch(index: int):
    if index < 0:
        raise PreviewError("Camera index must be nonnegative.")
    try:
        return subprocess.Popen(
            [
                "rpicam-vid",
                "--camera",
                str(index),
                "--nopreview",
                "--timeout",
                "0",
                "--width",
                str(_WIDTH),
                "--height",
                str(_HEIGHT),
                "--framerate",
                "10",
                "--codec",
                "yuv420",
                "--flush",
                "--output",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )
    except OSError as exc:
        raise PreviewError("Cannot start rpicam-vid. Check rpicam-apps.") from exc


class PiCamera:
    """One reader drains the pipe even while the face model is busy."""

    def __init__(self, index: int, *, stop: Event | None = None):
        self.captured_at = 0.0
        self._stop = stop or Event()
        if self._stop.is_set():
            raise PreviewError("Camera request cancelled.")
        self._closed = Event()
        self._changed = Condition()
        self._latest: tuple[float, bytearray] | None = None
        self._worker = Thread(target=self._drain, name="pi-camera", daemon=True)
        self._process = _launch(index)
        try:
            self._worker.start()
        except RuntimeError as exc:
            self._finish()
            raise PreviewError("Camera reader could not start.") from exc

    def isOpened(self) -> bool:
        return not self._closed.is_set() and not self._stop.is_set()

    def _frame(self, timeout: float) -> tuple[float, bytearray] | None:
        pipe = self._process.stdout
        data = bytearray(_FRAME_BYTES)
        remaining = memoryview(data)
        deadline = monotonic() + timeout
        while remaining:
            now = monotonic()
            if not self.isOpened() or now >= deadline:
                return None
            if not select([pipe], [], [], min(_POLL, deadline - now))[0]:
                continue
            if len(remaining) == _FRAME_BYTES:
                # Before the first bytes, never after inference or delivery.
                stamp = now
                deadline = min(deadline, now + _FRAME_SECONDS)
            count = pipe.readinto(remaining)
            if not count:
                return None
            remaining = remaining[count:]
        return stamp, data

    def _drain(self) -> None:
        try:
            timeout = _START_SECONDS
            while (frame := self._frame(timeout)) is not None:
                timeout = _FRAME_SECONDS
                with self._changed:
                    self._latest = frame
                    self._changed.notify()
        except OSError:
            # As with a truncated frame, wake the consumer with a failed read.
            return
        finally:
            self._finish()

    def read(self):
        import cv2
        import numpy as np

        with self._changed:
            # Never return an earlier frame for a new identity or object check.
            self._latest = None
            self._changed.wait_for(
                lambda: self._latest is not None or not self.isOpened(),
                _FRAME_SECONDS if self.captured_at else _START_SECONDS,
            )
            frame = self._latest
        if frame is None or not self.isOpened():
            self.release()
            return False, None
        stamp, data = frame
        yuv = np.frombuffer(data, dtype=np.uint8).reshape(_HEIGHT * 3 // 2, _WIDTH)
        image = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)
        if not self.isOpened():
            return False, None
        self.captured_at = stamp
        return True, image

    def release(self) -> None:
        self._closed.set()
        self._worker.join(timeout=_POLL + 2 * _STOP_SECONDS + 0.1)

    def _finish(self) -> None:
        self._closed.set()
        with self._changed:
            self._latest = None
            self._changed.notify_all()
        process = self._process
        process.stdout.close()
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=_STOP_SECONDS)
            except subprocess.TimeoutExpired:
                process.kill()
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=_STOP_SECONDS)
