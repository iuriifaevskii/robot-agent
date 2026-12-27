"""One bidirectional ESP32 link. Only a verified encounter may move the head."""

from collections.abc import Callable
from contextlib import closing, contextmanager, suppress
from secrets import randbelow
from threading import Event, Lock, Thread
from time import monotonic

from robot_agent.eyes import port_id
from robot_agent.face_watch import FRAME_MAX_AGE, FaceWatch
from robot_agent.objects import Box

_MAX_SEQUENCE = 2147483647
_HEARTBEAT = 0.15
_MANUAL_SECONDS = 3.0
_SHORT_SPEECH = 1.0
_CONFIRM_SECONDS = 0.20
_STEPS = {"left": (-100, 0), "right": (100, 0), "up": (0, -100), "down": (0, 100)}
UNAVAILABLE = "Керування головою зараз недоступне."
Target = tuple[float, Box]


def _fresh(target: Target | None) -> bool:
    if target is None:
        return False
    stamp, box = target
    return (
        0 <= monotonic() - stamp < FRAME_MAX_AGE
        and 0 <= box.x1 < box.x2 <= 1
        and 0 <= box.y1 < box.y2 <= 1
    )


class _Axis:
    """Start on sustained displacement, then follow to the inner band."""

    def __init__(self, outer: float, inner: float):
        self.outer = outer
        self.inner = inner
        self.reset()

    def reset(self) -> None:
        self.direction = 0
        self.since = 0.0
        self.active = False

    def step(self, stamp: float, center: float) -> int:
        error = center - 0.5
        centered = 0.5 - self.inner <= center <= 0.5 + self.inner
        if error * self.direction <= 0 or centered:
            self.reset()
        if not self.active:
            if 0.5 - self.outer < center < 0.5 + self.outer:
                self.reset()
                return 0
            if not self.direction:
                self.direction = 1 if error > 0 else -1
                self.since = stamp
            if stamp < self.since + _CONFIRM_SECONDS:
                return 0
            self.active = True
        return min(100, max(-100, round(error * 350)))


def _offset(center: float) -> float:
    # Ignore tiny face-box fluctuations, then use the full pupil range.
    delta = center - 0.5
    return 0.0 if abs(delta) < 0.025 else max(-1.0, min(1.0, 4 * delta))


class Link:
    """One outstanding request. A missing ACK disables motion until restart."""

    def __init__(self, port, report: Callable[[str], None]):
        self.port = port
        self.report = report
        self.failed = False
        self.sent = 0.0
        self.sequence = randbelow(_MAX_SEQUENCE) + 1

    def start(self) -> bool:
        if self.failed:
            return False
        try:
            # USB boot messages belong to the ESP32, never to this encounter.
            self.port.reset_input_buffer()
        except (OSError, ValueError):
            self.failed = True
            self.report("Neck link failed. Check the port and restart.")
            return False
        return self.send("S")

    def send(self, op: str, x: int = 0, y: int = 0) -> bool:
        if self.failed:
            return False
        seq = self.sequence
        self.sequence = seq % _MAX_SEQUENCE + 1
        packet = f"N {seq} {op} {x} {y}\n".encode()
        expected = f"A {seq}\n".encode()
        self.sent = monotonic()
        try:
            if self.port.write(packet) != len(packet):
                raise OSError("Short neck write")
            if self.port.read(len(expected)) != expected:
                raise OSError("Missing neck acknowledgement")
        except (OSError, ValueError):
            self.failed = True
            # Terminate any partial line, then halt. Never resend a move.
            with suppress(OSError, ValueError):
                self.port.write(f"!\nN {self.sequence} S 0 0\n".encode())
            self.report("Neck link failed. Check calibration and UART, then restart.")
            return False
        return True


@contextmanager
def neck_session(device: str, displays: tuple[str, str], report):
    """Open only in robot mode. Never reconnect or replay a physical command."""
    if not device:
        yield None
        return
    if any(name and port_id(device) == port_id(name) for name in displays):
        report("Neck disabled. AGENT_NECK_PORT must be separate from mouth and eyes.")
        yield None
        return
    try:
        import serial

        port = serial.Serial(
            device, baudrate=115200, timeout=0.08, write_timeout=0.05, exclusive=True
        )
    except (ImportError, OSError, ValueError):
        report("Neck disabled. Check AGENT_NECK_PORT and requirements-mouth.txt.")
        yield None
        return
    with closing(port):
        yield Link(port, report)


class Neck:
    """Serialize short UART transactions outside camera and audio callbacks."""

    def __init__(
        self,
        link: Link | None,
        watch: FaceWatch,
        capture,
        gaze: Callable[[float, float], None] | None = None,
    ):
        self._gaze = gaze
        self._item: Target | None = None
        self._pan = _Axis(0.15, 0.07)
        self._tilt = _Axis(0.12, 0.06)
        self.link = link
        self.watch = watch
        self.owner = watch.owner
        self.capture = capture
        self._lock = Lock()
        self._closed = Event()
        self._worker = Thread(target=self._run, daemon=True, name="neck")
        self._last = float("-inf")
        self._hold_until = 0.0
        self._stopped = False
        self._lost = False

    def __enter__(self):
        if self.link:
            self.link.start()
        if self._gaze or (self.link and not self.link.failed):
            self._worker.start()
        return self

    def __exit__(self, *_):
        self._closed.set()
        self.stop()
        if self._worker.is_alive():
            self._worker.join(timeout=0.5)

    def _face(self) -> Target | None:
        if (
            self._closed.is_set()
            or self.capture.failed.is_set()
            or self.owner is None
            or self.watch.owner != self.owner
        ):
            return None
        return self.watch.neck_target()

    def _send(self, op: str, *steps: int) -> bool:
        if not self.link or self.link.failed:
            return False
        return self.link.send(op, *steps)

    def _reset(self) -> None:
        self._pan.reset()
        self._tilt.reset()
        self._last = monotonic()

    def _clear_gaze(self) -> None:
        self._item = None
        if self._gaze:
            self._gaze(0.0, 0.0)

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._reset()
            self._clear_gaze()
            self._send("S")

    def command(self, action: str) -> str:
        with self._lock:
            if (
                self.capture.utterance is not None
                or self._hold_until == float("inf")
                or not _fresh(self._face())
            ):
                return UNAVAILABLE
            self._clear_gaze()
            self._reset()
            self._lost = False
            if action == "follow":
                connected = self._send("S")
                if not connected and not self._gaze:
                    return UNAVAILABLE
                self._stopped = False
                self._hold_until = 0.0
                return "Знову дивлюся на тебе." if connected else "Стежу лише очима."
            if action == "center":
                ok = self._send("C")
            elif action in _STEPS:
                ok = self._send("M", *_STEPS[action])
            else:
                return UNAVAILABLE
            self._hold_until = monotonic() + _MANUAL_SECONDS
            return "Команду прийнято." if ok else UNAVAILABLE

    def _follow_face(self, face: Target) -> None:
        stamp, box = face
        if stamp <= self._last or stamp < self._hold_until:
            return
        if stamp - self._last >= FRAME_MAX_AGE:
            self._reset()
        self._last = stamp
        moving = self._pan.active or self._tilt.active
        x, y = box.center
        pan, tilt = self._pan.step(stamp, x), self._tilt.step(stamp, y)
        if pan or tilt:
            self._send("M", pan, tilt)
        elif moving:
            self._send("S")

    def _look(self, face: Target) -> None:
        if not self._gaze:
            return
        if not _fresh(self._item):
            self._item = None
        _, box = self._item or face
        x, y = box.center
        self._gaze(_offset(x), _offset(y))

    def look_at_item(self, target: Target) -> None:
        """Use a single local observation for the pupils only."""
        with self._lock:
            face = self._face()
            if self._stopped or not self._gaze or self._hold_for_speech():
                return
            if _fresh(face) and _fresh(target):
                self._lost = False
                self._item = target
                self._look(face)

    def _hold_for_speech(self) -> bool:
        audio = self.capture
        # Capture starts transcription before it clears the utterance.
        # Read in the opposite order so we cannot miss both during handoff.
        speech = audio.utterance
        if audio.transcribing:
            return True
        if speech is None:
            return False
        # Hold for short stops. A longer sentence allows fresh face focus.
        return (
            monotonic() - speech.started < _SHORT_SPEECH
            or monotonic() < self._hold_until
            or bool(speech.quiet)
        )

    def _tick(self) -> None:
        face = self._face()
        if self._hold_for_speech() or not _fresh(face):
            if not self._lost:
                self._lost = True
                self._clear_gaze()
                self._reset()
                self._send("S")
        else:
            self._lost = False
            if not self._stopped:
                self._look(face)
                if self.link and not self.link.failed:
                    self._follow_face(face)
        if self.link and monotonic() - self.link.sent >= _HEARTBEAT:
            self._send("H")

    def _run(self) -> None:
        while not self._closed.wait(0.03):
            with self._lock:
                self._tick()

    @contextmanager
    def still(self):
        """Freeze the camera while comparing motion across a detection burst."""
        with self._lock:
            self._clear_gaze()
            self._reset()
            previous = self._hold_until
            self._hold_until = float("inf")
            self._send("S")
        try:
            yield
        finally:
            with self._lock:
                self._hold_until = previous
                self._reset()
