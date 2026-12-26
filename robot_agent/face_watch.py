"""One camera per encounter, with verified frames on explicit request."""

import shutil
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Condition, Event, Lock, Thread
from time import monotonic

from robot_agent.camera import PreviewError
from robot_agent.faces import (
    MIN_CONSISTENCY,
    MIN_GAP,
    MIN_SCORE,
    SAMPLES,
    FaceModel,
    Vector,
    match,
    reference,
    similarity,
)
from robot_agent.interrupt import Interrupted
from robot_agent.objects import Box

_INTERVAL = 0.2
FRAME_MAX_AGE = 0.75
_START_TIMEOUT = 8.0
# A native camera open/read can block beyond the caller's deadline. Do not
# accumulate additional workers or open a second handle while it unwinds.
_CAMERA = Lock()
_BOARD = Path("/proc/device-tree/model")


def camera_backend(value: str, model: Path = _BOARD) -> str:
    """Use the native Raspberry Pi camera stack only on Pi boards or by request."""
    backend = value.strip().lower() or "auto"
    if backend == "auto":
        try:
            pi = model.read_bytes().startswith(b"Raspberry Pi")
        except OSError:
            pi = False
        backend = "rpicam" if pi else "opencv"
    if backend not in {"opencv", "rpicam"}:
        raise PreviewError("Choose auto, opencv or rpicam for AGENT_CAMERA_BACKEND.")
    if backend == "rpicam" and shutil.which("rpicam-vid") is None:
        raise PreviewError(
            "Missing rpicam-vid. Run scripts/pi.sh setup for Camera Module 3 "
            "or select AGENT_CAMERA_BACKEND=opencv for a USB camera."
        )
    return backend


@dataclass(repr=False)
class _FrameRequest:
    after: float
    result: tuple[float, object, Box] | None = None


def _face_box(image, row) -> Box:
    height, width = image.shape[:2]
    x, y, w, h = map(float, row[:4])
    return Box(x / width, y / height, (x + w) / width, (y + h) / height)


def _near_known(vector: Vector, known: dict[str, Vector]) -> bool:
    return any(similarity(vector, v) >= MIN_SCORE - MIN_GAP for v in known.values())


class FaceWatch:
    """Bind one stable face. After loss only explicit revalidation may resume."""

    def __init__(
        self, camera_index: int, known: dict[str, Vector], *, backend: str = "opencv"
    ):
        self.owner: str | None = None
        self._index = camera_index
        self._backend = backend
        self._known = known
        self._anchor: Vector | None = None
        self._recent: deque[tuple[float, Vector]] = deque(maxlen=SAMPLES)
        self._retry: list[tuple[float, Vector]] = []
        self._until = 0.0
        self._lost: float | None = None
        self._request: _FrameRequest | None = None
        self._target: tuple[float, Box] | None = None
        self._changed = Condition()
        self._stop = Event()
        self._worker = Thread(target=self._run, name="face-watch", daemon=True)

    def __enter__(self):
        self._worker.start()
        ready = False
        try:
            with self._changed:
                self._changed.wait_for(
                    lambda: self.valid() or self._stop.is_set(), _START_TIMEOUT
                )
                if not self.valid():
                    raise PreviewError("A single stable face could not be verified.")
                ready = True
                return self
        finally:
            if not ready:
                self.close()

    def __exit__(self, *_):
        self.close()

    def close(self):
        self._stop.set()
        self._worker.join(timeout=0.5)

    def valid(self) -> bool:
        """Audio callbacks must never wait on camera I/O, inference or locks."""
        return not self._stop.is_set() and monotonic() < self._until

    def neck_target(self) -> tuple[float, Box] | None:
        """Read the verified owner's latest position without waiting for a frame."""
        target = self._target
        if target is None or self.owner is None or not self.valid():
            return None
        return target if monotonic() < target[0] + FRAME_MAX_AGE else None

    def next_frame(
        self, after: float, cancelled: Callable[[], bool]
    ) -> tuple[float, object, Box]:
        """Share one unmirrored image and its verified face with a waiting query."""
        with self._changed:
            if self.owner is None or self._request is not None:
                raise Interrupted
            request = self._request = _FrameRequest(after)
            try:
                while self._request is request and self.valid() and not cancelled():
                    if request.result is not None:
                        return request.result
                    self._changed.wait(0.02)
                raise Interrupted
            finally:
                # A cancelled worker's traceback can outlive the request.
                request.result = None
                if self._request is request:
                    self._request = None

    def samples(self) -> list[Vector]:
        """Collect fresh samples of the same person after the name step."""
        start = monotonic()
        with self._changed:
            self._changed.wait_for(
                lambda: not self.valid() or self._fresh(start),
                _START_TIMEOUT,
            )
            if self.owner is not None or not self.valid() or not self._fresh(start):
                raise PreviewError("Face changed or capture interrupted.")
            vectors = [v for _, v in self._recent]
            if _near_known(reference(vectors), self._known):
                raise PreviewError("Uncertain face. Enrollment cancelled.")
            return vectors

    def bind_enrolled(self, owner: str, vector: Vector) -> None:
        """Continue the same encounter with the newly confirmed reference."""
        with self._changed:
            if self.owner is not None or not self.valid():
                raise PreviewError("Enrollment interrupted.")
            known = {**self._known, owner: vector}
            if match([v for _, v in self._recent], known) != owner:
                raise PreviewError("Enrollment could not be verified.")
            self._known = known
            self.owner = owner

    def _fresh(self, start: float) -> bool:
        return len(self._recent) == SAMPLES and self._recent[0][0] >= start

    def resume(self, seconds: float) -> bool:
        """The grace period starts at the loss, even during a slow voice turn."""
        with self._changed:
            if self.owner is None or self._stop.is_set():
                return False
            if self.valid():
                return True
            deadline = self._pause(self._until) + seconds
            self._changed.wait_for(
                lambda: self._stop.is_set() or len(self._recent) == SAMPLES,
                max(0, deadline - monotonic()),
            )
            if self._stop.is_set() or len(self._recent) != SAMPLES:
                return False
            now = monotonic()
            if now >= deadline or now >= self._recent[-1][0] + FRAME_MAX_AGE:
                return False
            vectors = [v for _, v in self._recent]
            try:
                reference(vectors)
            except PreviewError:
                return False
            self._lost = None
            self._until = self._recent[-1][0] + FRAME_MAX_AGE
            return True

    def _pause(self, stamp: float) -> float:
        if self._lost is None:
            self._request = None
            self._target = None
            self._lost = stamp
            self._until = 0.0
            self._recent.clear()
        return self._lost

    def _same(self, vector: Vector) -> bool:
        if self.owner is None:
            return not _near_known(vector, self._known)
        score = similarity(vector, self._known[self.owner])
        other = max(
            (similarity(vector, v) for k, v in self._known.items() if k != self.owner),
            default=-1,
        )
        if other >= MIN_SCORE and other - score >= MIN_GAP:
            raise PreviewError("The person changed.")
        return score >= MIN_SCORE and score - other >= MIN_GAP

    def _bind(self):
        vectors = [v for _, v in self._recent]
        self.owner = match(vectors, self._known)
        anchor = reference(vectors)
        if self.owner is None:
            if self._retry:
                raise PreviewError("Ambiguous face.")
            if any(_near_known(v, self._known) for v in [*vectors, anchor]):
                self._retry = list(self._recent)
                self._recent.clear()
                return
        self._retry.clear()
        self._anchor = anchor

    def _check_retry(self, vector: Vector | None, now: float):
        """One fresh window, with uninterrupted presence of the same face."""
        last = self._recent[-1] if self._recent else self._retry[-1]
        if (
            vector is None
            or now - last[0] >= FRAME_MAX_AGE
            or any(similarity(vector, v) < MIN_CONSISTENCY for _, v in self._retry)
        ):
            raise PreviewError("Face changed during verification.")

    def _observe(self, vector: Vector | None, stamp: float):
        now = monotonic()
        if self._retry:
            self._check_retry(vector, now)
        if self._until and now >= self._until:
            self._pause(self._until)
        gap = self._recent and stamp - self._recent[-1][0] >= FRAME_MAX_AGE
        missing = vector is None or now - stamp >= FRAME_MAX_AGE
        if self._anchor is None and self._recent and (gap or missing):
            # A wake request must never follow a first subject out of frame.
            raise PreviewError("Lost the initial face.")
        if gap:
            self._recent.clear()
        if missing:
            self._recent.clear()
            if self._anchor is not None:
                self._pause(stamp)
            return
        if self._anchor is not None and (
            not self._same(vector) or similarity(vector, self._anchor) < MIN_CONSISTENCY
        ):
            self._recent.clear()
            self._pause(stamp)
            return
        self._recent.append((stamp, vector))
        if self._anchor is None and len(self._recent) == SAMPLES:
            self._bind()
        if self._anchor is not None and self._lost is None:
            self._until = stamp + FRAME_MAX_AGE

    def _run(self):
        if not _CAMERA.acquire(blocking=False):
            self._finish()
            return
        try:
            with suppress(ImportError, OSError, PreviewError):
                self._capture()
        finally:
            _CAMERA.release()
            self._finish()

    def _finish(self):
        self._stop.set()
        with self._changed:
            self._changed.notify_all()

    def _capture(self):
        import cv2

        try:
            model = FaceModel(cv2)
            if self._backend == "rpicam":
                from robot_agent.pi_camera import PiCamera

                camera = PiCamera(self._index, stop=self._stop)
            else:
                camera = cv2.VideoCapture(self._index)
            try:
                self._read(camera, model)
            finally:
                self._stop.set()
                camera.release()
        except cv2.error as exc:
            raise PreviewError("The local camera is unavailable.") from exc

    def _read(self, camera, model):
        due = 0.0
        while not self._stop.is_set():
            stamp = monotonic()
            ok, frame = camera.read()
            if not ok or frame is None or not frame.size:
                return
            if self._backend == "rpicam":
                stamp = camera.captured_at
            if stamp < due or monotonic() - stamp >= FRAME_MAX_AGE:
                continue
            due = stamp + _INTERVAL
            self._process(frame, stamp, model)

    def _process(self, frame, stamp, model):
        image, rows = model.observe(frame)
        if len(rows) > 1 and self._anchor is None:
            raise PreviewError("Multiple faces.")
        vector = model.feature(image, rows[0]) if len(rows) == 1 else None
        with self._changed:
            self._observe(vector, stamp)
            if self.owner is not None and self.valid():
                face = _face_box(image, rows[0])
                self._target = stamp, face
                if self._request is not None and stamp > self._request.after:
                    self._request.result = stamp, image, face
            self._changed.notify_all()
