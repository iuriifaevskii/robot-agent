"""One optional, write-only ESP32 eye display per voice session."""

import os
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from enum import Enum
from threading import Event, Thread

_HEARTBEAT = 0.5
_RETRY = 2.0
_FLASH = 0.6
_GAZE_REFRESH = 0.125
_CLEAR = b"G+00+00\n"


class Eye(Enum):
    IDLE = b"I\n"
    LISTENING = b"L\n"
    PROCESSING = b"P\n"
    SPEAKING = b"S\n"
    HAPPY = b"H\n"
    ERROR = b"E\n"
    STANDBY = b"Z\n"


ShowEyes = Callable[[Eye], None]


def ignore_eyes(_state: Eye) -> None:
    pass


def port_id(device: str) -> str:
    # Linux serial/by-id links and macOS call-in/call-out pairs can alias.
    return os.path.realpath(device).replace("/dev/tty.", "/dev/cu.", 1)


class _Display:
    """Voice and vision publish independently. Only the worker touches serial."""

    def __init__(self):
        self.changed = Event()
        self.closed = Event()
        self.current = Eye.IDLE
        self.flash = None
        self.look: tuple[bytes, float] | None = None

    def gaze(self, x: float, y: float) -> None:
        """Unmirrored camera offsets in [-1, 1]. Zero releases the gaze."""
        if self.current == Eye.STANDBY:
            return
        packet = _CLEAR
        if -1 <= x <= 1 and -1 <= y <= 1:
            packet = f"G{round(x * 99):+03d}{round(y * 99):+03d}\n".encode("ascii")
        now = time.monotonic()
        previous, stamp = self.look or (_CLEAR, 0.0)
        if packet == previous and (packet == _CLEAR or now - stamp < _GAZE_REFRESH):
            return
        self.look = packet, now
        self.changed.set()

    def __call__(self, state: Eye) -> None:
        # A brief reaction can survive a quick return to the prompt. No delayed
        # callback can resurrect an old state after an interruption or sleep.
        if state in (Eye.HAPPY, Eye.ERROR):
            self.current = Eye.IDLE
            self.flash = (state, time.monotonic() + _FLASH)
        else:
            if self.flash and state in (Eye.SPEAKING, Eye.STANDBY):
                self.flash = None
            elif state == self.current:
                return
            self.current = state
            if state == Eye.STANDBY:
                self.look = None
        self.changed.set()

    def _packet(self) -> tuple[bytes, float]:
        look = self.look
        now = time.monotonic()
        state, wait = self.current, _HEARTBEAT
        if flash := self.flash:
            reaction, until = flash
            if until > now:
                state, wait = reaction, min(until - now, wait)
        packet = state.value
        # Do not renew expired coordinates on reconnect or a state heartbeat.
        if look and state != Eye.STANDBY and now - look[1] < _GAZE_REFRESH:
            packet += look[0]
        return packet, wait

    def _send(self, port) -> None:
        while not self.closed.is_set():
            self.changed.clear()
            packet, wait = self._packet()
            if port.write(packet) != len(packet):
                raise OSError("incomplete eye command")
            self.changed.wait(wait)
        if self.look:
            port.write(_CLEAR)
        port.write(Eye.IDLE.value)

    def run(self, device, mouth, serial, report) -> None:
        warned = False
        while not self.closed.is_set():
            try:
                if mouth and port_id(device) == port_id(mouth):
                    raise OSError("AGENT_EYES_PORT and AGENT_MOUTH_PORT must differ")
                with closing(
                    serial.Serial(device, baudrate=115200, timeout=0, write_timeout=0.1)
                ) as port:
                    # A fresh heartbeat restores the current pose after USB reset.
                    self._send(port)
            except (OSError, ValueError) as exc:
                if not warned:
                    report(f"Eyes unavailable ({exc}). Voice continues. Retrying.")
                    warned = True
                self.closed.wait(_RETRY)


@contextmanager
def eye_session(
    device: str, mouth: str, report: Callable[[str], None]
) -> Iterator[ShowEyes]:
    if not device:
        yield ignore_eyes
        return
    try:
        import serial
    except (ImportError, OSError):
        report("Eyes disabled. Install requirements-mouth.txt for pyserial.")
        yield ignore_eyes
        return
    display = _Display()
    worker = Thread(
        target=display.run,
        args=(device, mouth, serial, report),
        name="eye-display",
        daemon=True,
    )
    worker.start()
    try:
        yield display
    finally:
        display.closed.set()
        display.changed.set()
        worker.join(timeout=0.5)
