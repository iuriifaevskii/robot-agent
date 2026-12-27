import io
import select
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import calibrate_neck as bench

_FIRMWARE = Path(__file__).resolve().parents[1] / "firmware/robot_neck/test"
_MARKS = (
    "begin",
    "c",
    "mark tilt",
    "u",
    "mark up",
    "c",
    "d",
    "mark down",
    "l",
    "mark right",
    "r",
    "fine",
    "r",
    "mark pan",
    "normal",
    "r",
    "mark left",
)


@unittest.skipUnless(shutil.which("c++"), "the ESP32 host fixture requires C++11")
class CalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.binary = Path(folder) / "neck"
        subprocess.run(
            [
                "c++",
                "-std=c++11",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{_FIRMWARE}",
                _FIRMWARE / "bench.cpp",
                "-o",
                cls.binary,
            ],
            check=True,
        )

    def setUp(self):
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(self.output))
        self.fw = self.enterContext(
            subprocess.Popen(
                [self.binary], stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0
            )
        )
        self.port = Mock()
        self.port.write.side_effect = self.write
        self.serial = Mock(Serial=Mock(return_value=self.port))
        self.enterContext(patch.dict(sys.modules, serial=self.serial))
        self.enterContext(patch.object(sys, "argv", ["bench", "/dev/cu.neck"]))
        self.stdin = self.enterContext(patch.object(sys, "stdin"))
        self.stdin.isatty.return_value = True
        self.read = self.enterContext(patch.object(bench, "_read"))
        self.sleep = self.enterContext(patch.object(bench.time, "sleep"))
        self.sleep.side_effect = self.advance

    def exchange(self, frame):
        self.fw.stdin.write(frame)
        self.assertTrue(select.select([self.fw.stdout], [], [], 2)[0])
        return self.fw.stdout.readline()

    def advance(self, seconds):
        self.assertEqual(self.exchange(f"@{round(seconds * 1000)}\n".encode()), b"ok\n")

    def write(self, frame):
        for line in frame.splitlines(keepends=True):
            self.port.read_until.return_value = self.exchange(line)
        return len(frame)

    def packets(self):
        return [
            line.split(maxsplit=2)[2]
            for call in self.port.write.call_args_list
            for line in call.args[0].decode().splitlines()
            if line.startswith("B ")
        ]

    def run_bench(self, *commands, status=0):
        self.port.close.reset_mock()
        self.read.side_effect = commands
        self.assertEqual(bench.main(), status, self.output.getvalue())
        self.port.close.assert_called_once()

    def test_port_and_terminal_are_required_before_opening(self):
        for args, interactive in [([], True), ([" "], True), (["/dev/cu.neck"], False)]:
            sys.argv[1:] = args
            self.stdin.isatty.return_value = interactive
            with self.assertRaises(SystemExit) as error:
                bench.main()
            self.assertEqual(error.exception.code, 2)
        self.serial.Serial.assert_not_called()

    def test_unavailable_port(self):
        self.serial.Serial.side_effect = OSError("busy")
        self.assertEqual(bench.main(), 1)
        self.read.assert_not_called()

    def test_old_firmware_cannot_start_a_session(self):
        self.port.read_until.side_effect = [b""]
        self.run_bench("c", status=1)
        self.assertEqual(self.packets(), ["O 0 0", "S 0 0"])
        self.read.assert_not_called()

    def test_invalid_or_partial_status_fails_closed(self):
        for frame in (
            b"K 2 0" + b" 0" * 16 + b"\n",
            b"K 1 1" + b" 0" * 16 + b"\n",
            b"K 1 0" + b" 0" * 16,
            b"K 1 0 1" + b" 0" * 15 + b"\n",
        ):
            with self.assertRaises(ValueError):
                bench.State.parse(frame, 1)

    def test_locked_setup_and_center_are_required(self):
        self.run_bench(
            "c", "r", "begin 101", "begin 9", "begin 50", "u", "mark pan", "c r", "q"
        )
        self.assertEqual(self.serial.Serial.call_args.args, ("/dev/cu.neck",))
        self.assertEqual(self.packets(), ["O 0 0", "T 50 0", "Q 0 0"])

    def test_handshake_heartbeats_and_hold_for_each_motion(self):
        self.run_bench("begin", "c", "r", "fine", "l", "u", "normal", "d", "bad", "q")
        expected = ["O 0 0", "T 100 0"]
        for move in ("C 0 0", "M 100 0", "M -50 0", "M 0 -50", "M 0 100"):
            expected.extend(["S 0 0", move])
            expected.extend(["H 0 0"] * (30 if move.startswith("C") else 5))
            expected.extend(["S 0 0", "D 0 0"])
        self.assertEqual(self.packets(), [*expected, "Q 0 0"])

    def test_steps_clip_at_limit_and_do_not_repeat(self):
        self.run_bench("begin", "c", "fine", "l", "normal", *(["l"] * 12), "q")
        moves = [p for p in self.packets() if p.startswith("M")]
        self.assertEqual(moves, ["M -50 0", *(["M -100 0"] * 9), "M -50 0"])
        self.assertIn("PAN 1400 мкс", self.output.getvalue())

    def test_save_readback_and_reopen_use_both_axes_and_inversion(self):
        self.run_bench(*_MARKS, "show", "save", "q")
        self.assertIn("Збережено та перевірено", self.output.getvalue())
        self.output.seek(0)
        self.output.truncate()
        self.run_bench("show", "c", "r", "q")
        output = self.output.getvalue()
        self.assertIn("PAN (1490, 1505, 1515, 1)", output)
        self.assertIn("TILT (1490, 1500, 1510, 0)", output)
        self.assertIn("PAN 1504 мкс", output)
        self.assertEqual(self.packets().count("V 1 1"), 1)

    def test_load_quit_and_confirmed_reset(self):
        self.run_bench(*_MARKS, "save", "expand pan low", "r", "load", "q")
        self.assertEqual(self.packets()[-3:], ["F -1 0", "L 0 0", "Q 0 0"])
        self.assertIn("PAN (1480, 1505, 1515, 1)", self.output.getvalue())
        self.run_bench("reset", "cancel", "c", "reset", "erase", "c", "q")
        self.assertEqual(self.packets().count("R -1 -1"), 1)
        self.assertEqual(self.packets()[-2:], ["R -1 -1", "Q 0 0"])
        self.run_bench("c", "q")
        self.assertEqual(self.packets()[-2:], ["O 0 0", "Q 0 0"])

    def test_unsaved_and_inconsistent_marks_are_never_written(self):
        self.run_bench("begin", "c", "mark pan", "save", "q")
        self.run_bench(*_MARKS, "mark pan", "save", "load", "q")
        self.run_bench(*_MARKS, "q")
        self.assertNotIn("V 1 1", self.packets())
        self.assertEqual(self.packets().count("T 100 0"), 3)

    def fail_on(self, op, result):
        def read(*_):
            if self.port.write.call_args.args[0].split()[2] == op:
                if isinstance(result, Exception):
                    raise result
                return result
            return self.port.read_until.return_value

        self.port.read_until.side_effect = read

    def test_lost_save_ack_does_not_retry_or_report_success(self):
        self.fail_on(b"V", b"")
        self.run_bench(*_MARKS, "save", "save", status=1)
        self.assertEqual(self.packets()[-2:], ["V 1 1", "S 0 0"])
        self.assertEqual(self.packets().count("V 1 1"), 1)
        self.assertNotIn("Збережено", self.output.getvalue())

    def test_lost_move_ack_aborts_without_replay(self):
        self.fail_on(b"M", b"")
        self.run_bench("begin", "c", "r", "l", status=1)
        self.assertEqual(self.packets()[-2:], ["M 100 0", "S 0 0"])

    def test_interruption_during_motion_attempts_hold(self):
        self.sleep.side_effect = [None, KeyboardInterrupt]
        self.run_bench("begin", "c", status=130)
        self.assertEqual(self.packets()[-3:], ["C 0 0", "S 0 0", "Q 0 0"])

    def test_disconnected_heartbeat_ends_the_session(self):
        self.fail_on(b"H", OSError("disconnected"))
        self.run_bench("begin", "c", "r", status=1)
        self.assertEqual(self.packets()[-3:], ["C 0 0", "H 0 0", "S 0 0"])

    def test_eof_releases_without_moving(self):
        self.run_bench(EOFError)
        self.assertEqual(self.packets(), ["O 0 0", "Q 0 0"])
