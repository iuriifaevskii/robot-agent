"""Manual MG995 bench. Run from the checkout with python -m scripts.calibrate_neck."""

import argparse
import re
import sys
import termios
import time
from dataclasses import dataclass, field
from pathlib import Path

from robot_agent.neck import Link, neck_session

_SKETCH = Path(__file__).resolve().parents[1] / "firmware/robot_neck/robot_neck.ino"
_HALF = 1000  # Firmware units from neutral to either end.
_STEP = {"normal": 100, "fine": 50}
_DIRECTION = {"l": (-1, 0), "r": (1, 0), "u": (0, -1), "d": (0, 1)}
_PERIOD = 0.1  # Keep well inside the 450 ms watchdog.
_HELP = """c центр PAN + TILT | l/r поворот | u/d нахил | fine 5% | normal 10%
mark left / mark pan / mark right — ліворуч, центр, праворуч
mark up / mark tilt / mark down — верхня межа, центр, нижня межа
show результати | h підказка | q вихід | Ctrl+C перервати
Вихід не вимикає живлення серво. Тримай вимикач поруч."""


def _valid(low: int, center: int, high: int) -> bool:
    return 1000 <= low <= center - 10 and center + 10 <= high <= 2000


@dataclass
class Axis:
    name: str
    points: tuple[str, str, str]
    limits: tuple[int, int, int]
    inverted: bool
    position: int = 0
    marks: dict[str, int] = field(default_factory=dict)

    def pulse(self) -> int:
        """Nominal command before PWM rounding. The link has no encoder feedback."""
        low, center, high = self.limits
        offset = -self.position if self.inverted else self.position
        span = center - low if offset < 0 else high - center
        return center + int(span * offset / _HALF)

    def summary(self) -> str:
        missing = [point for point in self.points if point not in self.marks]
        if missing:
            return f"{self.name} — ще познач {', '.join(missing)}"
        first, center, last = (self.marks[point] for point in self.points)
        low, high = sorted((first, last))
        if not _valid(low, center, high):
            return f"{self.name} — перевір центр та обидві межі (мінімум 10 мкс)."
        values = f"{low}, {center}, {high}, {str(first > last).lower()}"
        return f"constexpr neck::Calibration {self.name} = {{{values}}};"


def _axis(sketch: str, name: str, points: tuple[str, str, str]) -> Axis:
    # Read literal constants only. Never assume the example limits were flashed.
    matches = re.findall(
        rf"^\s*constexpr\s+neck::Calibration\s+{name}\s*=\s*\{{"
        r"\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(true|false)\s*\}\s*;",
        sketch,
        re.MULTILINE,
    )
    if len(matches) == 1:
        low, center, high, flag = matches[0]
        limits = int(low), int(center), int(high)
        if _valid(*limits):
            return Axis(name, points, limits, flag == "true")
    raise ValueError(f"Перевір {name} ({_SKETCH.name}).")


def _move(link: Link, center: bool, pan: int, tilt: int) -> bool:
    # A human pause can exceed the watchdog. Start a fresh sequence with S.
    if not link.start():
        return False
    try:
        accepted = link.send("C") if center else link.send("M", pan, tilt)
        if not accepted:
            return False
        for _ in range(30 if center else 5):
            time.sleep(_PERIOD)
            if not link.send("H"):
                return False
    finally:
        link.send("S")
    return not link.failed


def _read() -> str:
    # Discard keystrokes queued during motion before asking for another step.
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    return input("> ").strip().lower()


def _mark(key: str, axes: tuple[Axis, Axis]) -> None:
    point = key.removeprefix("mark ")
    for axis in axes:
        if point in axis.points:
            axis.marks[point] = axis.pulse()
            print(f"{point} = {axis.marks[point]} мкс. {axis.summary()}")
            return
    print("Невідома точка. Введи h для підказки.")


def _jog(link: Link, axes: tuple[Axis, Axis], key: str, step: int) -> bool:
    pan, tilt = axes
    dx, dy = _DIRECTION.get(key, (0, 0))
    x = max(-_HALF, min(_HALF, pan.position + dx * step))
    y = max(-_HALF, min(_HALF, tilt.position + dy * step))
    if key != "c" and (x, y) == (pan.position, tilt.position):
        print("Досягнуто межі скетчу.")
        return True
    if not _move(link, key == "c", x - pan.position, y - tilt.position):
        return False
    pan.position, tilt.position = (0, 0) if key == "c" else (x, y)
    print(f"Задано PAN {pan.pulse()} мкс, TILT {tilt.pulse()} мкс.")
    return True


def _session(link: Link, pan: Axis, tilt: Axis) -> int:
    centered = False
    step = _STEP["normal"]
    print(_HELP)
    print("ESP32 відповів. Почни з c після перевірки OE та живлення.")
    print("Позначай фактичні напрямки з боку робота. Скопіюй результат із show.")
    while True:
        key = _read()
        if key in {"show", "q"}:
            print(pan.summary(), tilt.summary(), sep="\n")
            if key == "q":
                return 0
        elif key in _STEP:
            step = _STEP[key]
            print(f"Крок {step // 10}% від центру до межі.")
        elif key == "h":
            print(_HELP)
        elif not centered and key != "c":
            print("Спочатку введи c для центрування PAN + TILT.")
        elif key.startswith("mark "):
            _mark(key, (pan, tilt))
        elif key == "c" or key in _DIRECTION:
            if not _jog(link, (pan, tilt), key, step):
                return 1
            centered = True
        else:
            print("Невідома команда. Введи h для підказки.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ручна перевірка двох MG995")
    parser.add_argument("port", help="Порт ESP32 шиї, наприклад /dev/cu.usbserial-123")
    port = parser.parse_args().port.strip()
    if not port or not sys.stdin.isatty():
        parser.error("Потрібні порт ESP32 та інтерактивний термінал.")
    try:
        sketch = _SKETCH.read_text(encoding="utf-8")
        pan = _axis(sketch, "PAN", ("left", "pan", "right"))
        tilt = _axis(sketch, "TILT", ("up", "tilt", "down"))
        print("Звір локальні параметри з прошитими. Положення вала не вимірюється.")
        for axis in (pan, tilt):
            print(f"{axis.name} {axis.limits} мкс, invert={axis.inverted}")
        with neck_session(port, ("", ""), print) as link:
            if link is None:
                print(f"Перевір порт {port}, закрий Serial Monitor, перевір pySerial.")
                return 1
            time.sleep(2)
            if not link.start():
                print("Перевір порт, USB_BENCH, CALIBRATED та I²C.")
                return 1
            return _session(link, pan, tilt)
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print()
        print("Перевірку перервано. Вимкни живлення серво.")
        return 130
    except (OSError, ValueError, termios.error) as exc:
        print(exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
