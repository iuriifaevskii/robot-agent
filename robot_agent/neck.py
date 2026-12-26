"""One bidirectional ESP32 link. Only a verified encounter may move the head."""

from collections.abc import Callable
from contextlib import closing, contextmanager, suppress
from secrets import randbelow
from threading import Event, Lock, Thread
from time import monotonic

from robot_agent.eyes import port_id
from robot_agent.face_watch import FRAME_MAX_AGE, FaceWatch
from robot_agent.objects import Box, Observation
from robot_agent.objects_runtime import ObjectReader

_MAX_SEQUENCE = 2147483647
_HEARTBEAT = 0.15
_MANUAL_SECONDS = 3.0
_SHORT_SPEECH = 1.0
_GLANCE_SECONDS = 2.5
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


def _step(center: float) -> int:
    # Proportional correction, with a quiet zone near the optical axis.
    error = center - 0.5
    if 0.44 <= center <= 0.56:
        return 0
    return min(100, max(-100, round(error * 350)))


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

    def __init__(self, link: Link, watch: FaceWatch, capture):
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
        self._glance = None

    def __enter__(self):
        if self.link.start():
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

    def stop(self) -> None:
        with self._lock:
            self._stopped = True
            self._glance = None
            self.link.send("S")

    def command(self, action: str) -> str:
        with self._lock:
            if (
                self.link.failed
                or self.capture.active.is_set()
                or not _fresh(self._face())
            ):
                return UNAVAILABLE
            self._glance = None
            self._lost = False
            if action == "follow":
                if not self.link.send("S"):
                    return UNAVAILABLE
                self._stopped = False
                self._hold_until = 0.0
                return "Знову дивлюся на тебе."
            if action == "center":
                ok = self.link.send("C")
            elif action in _STEPS:
                ok = self.link.send("M", *_STEPS[action])
            else:
                return UNAVAILABLE
            self._hold_until = monotonic() + _MANUAL_SECONDS
            return "Команду прийнято." if ok else UNAVAILABLE

    def _aim(self, target: Target) -> None:
        stamp, box = target
        if stamp <= self._last:
            return
        self._last = stamp
        self._lost = False
        x, y = map(_step, box.center)
        if x or y:
            self.link.send("M", x, y)

    def _interrupting(self) -> bool:
        audio = self.capture
        if audio.doubtful or audio.transcribing or audio.gate.paused:
            return True
        if not audio.active.is_set():
            return False
        # Freeze at onset for short stops. While the person keeps speaking,
        # allow face focus only, never a manual slew or an old hand target.
        return (
            monotonic() - audio.started < _SHORT_SPEECH
            or monotonic() < self._hold_until
            or audio.gate.playing
            or not audio.segmenter.speech
            or bool(audio.segmenter.quiet)
            or not audio.clips.empty()
        )

    def _tick(self) -> None:
        face = self._face()
        if self._interrupting() or not _fresh(face):
            if not self._lost:
                self._lost = True
                self._glance = None
                self.link.send("S")
        else:
            self._lost = False
            if not self._stopped and monotonic() >= self._hold_until:
                self._aim(face)
        if monotonic() - self.link.sent >= _HEARTBEAT:
            self.link.send("H")

    def _run(self) -> None:
        while not self._closed.wait(0.03) and not self.link.failed:
            with self._lock:
                self._tick()

    @contextmanager
    def still(self):
        """Freeze the camera while comparing motion across a detection burst."""
        with self._lock:
            self._glance = None
            previous = self._hold_until
            self._hold_until = float("inf")
            self.link.send("S")
        try:
            yield
        finally:
            with self._lock:
                if self._hold_until == float("inf"):
                    self._hold_until = previous

    def glance(self, reader: ObjectReader, result: Observation) -> None:
        """Only fresh geometry can direct motion. A spoken label cannot."""
        token = object()
        speech = self.capture.active

        def cancelled():
            return (
                self._glance is not token
                or self.link.failed
                or speech.is_set()
                or self.capture.doubtful
                or self.capture.transcribing
                or monotonic() >= self._hold_until
                or not _fresh(self._face())
            )

        def update(target: Target):
            with self._lock:
                if not cancelled() and _fresh(target):
                    self._aim(target)

        with self._lock:
            if self._stopped or not _fresh(result.target) or not _fresh(self._face()):
                return
            self._glance = token
            self._hold_until = monotonic() + _GLANCE_SECONDS
        update(result.target)
        if not cancelled():
            reader.glance(self.watch, result, cancelled, update)
