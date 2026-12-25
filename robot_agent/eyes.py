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


def _port_id(device: str) -> str:
    # Linux serial/by-id links and macOS call-in/call-out pairs can alias.
    return os.path.realpath(device).replace("/dev/tty.", "/dev/cu.", 1)


class _Display:
    """Only the conversation thread publishes. Only the worker touches serial."""

    def __init__(self):
        self.changed = Event()
        self.closed = Event()
        self.current = Eye.IDLE
        self.flash = None

    def show(self, state: Eye) -> None:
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
        self.changed.set()

    def _packet(self) -> tuple[bytes, float]:
        if flash := self.flash:
            state, until = flash
            remaining = until - time.monotonic()
            if remaining > 0:
                return state.value, min(remaining, _HEARTBEAT)
        return self.current.value, _HEARTBEAT

    def _send(self, port) -> None:
        while not self.closed.is_set():
            self.changed.clear()
            packet, wait = self._packet()
            if port.write(packet) != len(packet):
                raise OSError("incomplete eye command")
            self.changed.wait(wait)
        port.write(Eye.IDLE.value)

    def run(self, device, mouth, serial, report) -> None:
        warned = False
        while not self.closed.is_set():
            try:
                if mouth and _port_id(device) == _port_id(mouth):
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
        yield display.show
    finally:
        display.closed.set()
        display.changed.set()
        worker.join(timeout=0.5)
