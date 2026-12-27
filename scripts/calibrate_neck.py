"""Manual MG995 bench. Run from the checkout with python -m scripts.calibrate_neck."""

import argparse
import re
import sys
import termios
import time
from contextlib import suppress
from dataclasses import dataclass

from robot_agent.neck import Link, neck_session

_HALF = 1000
_STEP = {"normal": 100, "fine": 50}
_DIRECTION = {"l": (-1, 0), "r": (1, 0), "u": (0, -1), "d": (0, 1)}
_POINTS = ("left", "pan", "right", "up", "tilt", "down")
_EXPAND = {
    "pan low": (-1, 0),
    "pan high": (1, 0),
    "tilt low": (0, -1),
    "tilt high": (0, 1),
}
_PERIOD = 0.1  # Keep well inside the 450 ms motion watchdog.
_HELP = """begin [10..100] перше калібрування, півхід від 1500 мкс (типово 100)
c центр PAN + TILT | l/r поворот | u/d нахил | fine 5% | normal 10%
mark left / mark pan / mark right — ліворуч, центр, праворуч
mark up / mark tilt / mark down — верхня межа, центр, нижня межа
expand pan low / expand pan high / expand tilt low / expand tilt high — ще 10 мкс
show перегляд | save запис пари | load відкинути зміни | reset стерти
h підказка | q вихід без запису | Ctrl+C перервати
Підпирай голову. Зміна діапазону, save, load, reset та вихід вимикають PWM.
Живлення серво вимикай окремо. Тримай вимикач поруч."""

Limits = tuple[int, int, int, int]


def _valid(low: int, center: int, high: int, invert: int) -> bool:
    span_ok = 1000 <= low <= center - 10 and center + 10 <= high <= 2000
    return span_ok and invert in (0, 1)


@dataclass(frozen=True)
class Axis:
    limits: Limits
    position: int
    marks: tuple[int, int, int]

    def valid(self) -> bool:
        low, _, high, _ = self.limits
        return (
            _valid(*self.limits)
            and -_HALF <= self.position <= _HALF
            and all(p == 0 or low <= p <= high for p in self.marks)
        )

    def pulse(self) -> int:
        """Nominal command before PWM rounding, using the controller's position."""
        low, center, high, invert = self.limits
        offset = -self.position if invert else self.position
        span = center - low if offset < 0 else high - center
        return center + int(span * offset / _HALF)

    def proposal(self) -> Limits | None:
        first, center, last = self.marks
        limits = min(first, last), center, max(first, last), int(first > last)
        return limits if _valid(*limits) else None

    def show(self, name: str, points: tuple[str, ...]) -> None:
        print(f"{name} {self.limits}, задано {self.pulse()} мкс")
        for point, value in zip(points, self.marks, strict=True):
            print(f"  {point} = {value or '—'}")
        if limits := self.proposal():
            print(f"  Для запису {limits}")
        elif all(self.marks):
            print("  Перевір центр та межі. Мінімум 10 мкс зліва та справа.")


@dataclass(frozen=True)
class State:
    mode: int  # 0 locked, 1 persisted, 2 volatile trial
    pan: Axis
    tilt: Axis

    @classmethod
    def parse(cls, reply: bytes, seq: int) -> "State":
        pattern = f"K {seq} ".encode() + rb"[012]( -?[0-9]{1,4}){16}\n"
        if not re.fullmatch(pattern, reply):
            raise ValueError("Invalid or missing calibration reply")
        mode, *data = map(int, reply.split()[2:])
        pan = Axis(tuple(data[:4]), data[8], tuple(data[10:13]))
        tilt = Axis(tuple(data[4:8]), data[9], tuple(data[13:]))
        if (mode and not (pan.valid() and tilt.valid())) or (not mode and any(data)):
            raise ValueError("Invalid controller settings")
        return cls(mode, pan, tilt)

    def show(self) -> None:
        if not self.mode:
            print("Немає чинного калібрування. Керування заблоковано.")
            print("Звір допустимі імпульси. Введи begin для 1400…1600 мкс.")
            return
        print("Параметри NVS" if self.mode == 1 else "Тимчасові параметри")
        print("Мінімум, центр, максимум (мкс), інверсія (1 = так)")
        self.pan.show("PAN", _POINTS[:3])
        self.tilt.show("TILT", _POINTS[3:])


def _read() -> str:
    # Discard keystrokes queued during motion before asking for another step.
    termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
    return input("> ").strip().lower()


class Bench:
    """A separate B session. Never fall back to robot commands on old firmware."""

    def __init__(self, link: Link):
        self.port = link.port
        self.sequence = link.sequence
        self.failed = False
        self.centered = False
        self.step = _STEP["normal"]
        self.state: State

    def send(self, op: str, x: int = 0, y: int = 0) -> None:
        seq = self.sequence
        self.sequence = seq % 2147483647 + 1
        packet = f"B {seq} {op} {x} {y}\n".encode()
        try:
            self.port.timeout = 1.0 if op in "OVLRQ" else 0.08
            if self.port.write(packet) != len(packet):
                raise OSError("Short bench write")
            reply = self.port.read_until(b"\n", 112)
            if op in "SMCHQ":
                if reply != f"A {seq}\n".encode():
                    raise OSError("Missing bench acknowledgement")
            else:
                self.state = State.parse(reply, seq)
        except (OSError, ValueError, KeyboardInterrupt):
            self.failed = True
            # A partial line or a lost ACK must never replay a move or NVS write.
            with suppress(OSError, ValueError):
                self.port.write(f"!\nB {self.sequence} S 0 0\n".encode())
            raise

    def move(self, key: str) -> None:
        if not self.state.mode or (not self.centered and key != "c"):
            print("Спочатку підготуй діапазон та введи c.")
            return
        dx, dy = _DIRECTION.get(key, (0, 0))
        x = self._delta(self.state.pan.position, dx)
        y = self._delta(self.state.tilt.position, dy)
        if key != "c" and not (x or y):
            print("Досягнуто межі діапазону.")
            return
        self.send("S")
        try:
            self.send("C" if key == "c" else "M", x, y)
            for _ in range(30 if key == "c" else 5):
                time.sleep(_PERIOD)
                self.send("H")
        finally:
            if not self.failed:
                self.send("S")
        self.send("D")
        pan, tilt = self.state.pan, self.state.tilt
        if key == "c" and (pan.position or tilt.position):
            raise ValueError("Center not reached")
        self.centered = True
        print(f"Задано PAN {pan.pulse()} мкс, TILT {tilt.pulse()} мкс.")

    def _delta(self, position: int, direction: int) -> int:
        target = position + direction * self.step
        return max(-_HALF, min(_HALF, target)) - position

    def mark(self, point: str) -> None:
        if not self.centered or point not in _POINTS:
            print("Введи c перед позначенням. Перевір назву точки через h.")
            return
        self.send("P", _POINTS.index(point) + 1)
        self.state.show()

    def change(self, op: str, x: int = 0, y: int = 0) -> None:
        self.send(op, x, y)
        self.centered = False
        self.state.show()
        if self.state.mode:
            print("PWM вимкнено. Після перевірки OE та живлення введи c.")

    def begin(self, key: str) -> None:
        value = key[6:] if key != "begin" else "100"
        if self.state.mode:
            print("Діапазон уже задано. Введи c.")
        elif not re.fullmatch(r"[1-9][0-9]|100", value):
            print("Допустимий півхід 10…100 мкс. Наприклад, введи begin 50.")
        else:
            self.change("T", int(value))

    def expand(self, boundary: str) -> None:
        if not self.state.mode or boundary not in _EXPAND:
            print("Потрібен активний діапазон. Введи h для підказки.")
            return
        x, y = _EXPAND[boundary]
        low, _, high, _ = (self.state.pan if x else self.state.tilt).limits
        if (x + y < 0 and low < 1010) or (x + y > 0 and high > 1990):
            print("Розширення поза межами 1000…2000 мкс.")
            return
        self.change("F", x, y)

    def save(self) -> None:
        pan, tilt = self.state.pan.proposal(), self.state.tilt.proposal()
        if not pan or not tilt:
            print("Перевір шість позначок через show. Запис скасовано.")
            return
        self.change("V", 1, 1)
        actual = self.state.mode, self.state.pan.limits, self.state.tilt.limits
        if actual != (1, pan, tilt):
            raise ValueError("ESP32 readback differs from the marked points")
        print("Збережено та перевірено PAN + TILT на ESP32.")

    def reset(self) -> None:
        print("Підпирай голову. Вимкни живлення серво. Введи erase для стирання.")
        if _read() != "erase":
            print("Скидання скасовано.")
            return
        self.change("R", -1, -1)
        if self.state.mode:
            raise ValueError("ESP32 reset not confirmed")

    def command(self, key: str) -> None:
        if key == "c" or key in _DIRECTION:
            self.move(key)
        elif key in _STEP:
            self.step = _STEP[key]
            print(f"Крок {self.step // 10}% від центру до межі.")
        elif key.startswith("mark "):
            self.mark(key[5:])
        elif key.startswith("expand "):
            self.expand(key[7:])
        elif key == "begin" or key.startswith("begin "):
            self.begin(key)
        elif key == "show":
            self.send("D")
            self.state.show()
        elif key == "load":
            self.change("L")
        elif key == "save":
            self.save()
        elif key == "reset":
            self.reset()
        else:
            print(_HELP)

    def run(self) -> None:
        time.sleep(2)
        self.port.reset_input_buffer()
        print(_HELP)
        print("ESP32 показує задані імпульси. Положення вала не вимірюється.")
        self.change("O")
        try:
            while (key := _read()) != "q":
                self.command(key)
        finally:
            if not self.failed:
                self.send("Q")


def main() -> int:
    parser = argparse.ArgumentParser(description="Ручна перевірка двох MG995")
    parser.add_argument("port", help="Порт ESP32 шиї, наприклад /dev/cu.usbserial-123")
    port = parser.parse_args().port.strip()
    if not port or not sys.stdin.isatty():
        parser.error("Потрібні порт ESP32 та інтерактивний термінал.")
    try:
        with neck_session(port, ("", ""), print) as link:
            if link is None:
                print(f"Перевір порт {port}, закрий Serial Monitor, перевір pySerial.")
                return 1
            Bench(link).run()
            return 0
    except EOFError:
        return 0
    except KeyboardInterrupt:
        print()
        print("Перевірку перервано. Вимкни живлення серво.")
        return 130
    except (OSError, ValueError, termios.error) as exc:
        print(exc, file=sys.stderr)
        print("Вимкни живлення серво. Перевір прошивку, порт, власника та I²C.")
        print("Після усунення проблеми натисни EN. Звір дані NVS після запуску.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
