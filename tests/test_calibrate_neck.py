import io
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import Mock, patch

from scripts import calibrate_neck as bench

_SKETCH = """
constexpr neck::Calibration PAN = {1380, 1500, 1600, false};
constexpr neck::Calibration TILT = {1400, 1500, 1640, true};
"""


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(self.output))
        self.port = Mock()
        self.port.write.side_effect = len
        self.port.read.side_effect = self.ack
        self.serial = Mock(Serial=Mock(return_value=self.port))
        self.enterContext(patch.dict(sys.modules, serial=self.serial))
        self.enterContext(patch.object(sys, "argv", ["bench", "/dev/cu.neck"]))
        self.stdin = self.enterContext(patch.object(sys, "stdin"))
        self.stdin.isatty.return_value = True
        self.read = self.enterContext(patch.object(bench, "_read"))
        self.sleep = self.enterContext(patch.object(bench.time, "sleep"))
        self.sketch = self.enterContext(patch.object(bench, "_SKETCH"))
        self.sketch.read_text.return_value = _SKETCH

    def ack(self, _size):
        sequence = self.port.write.call_args.args[0].split()[1]
        return b"A " + sequence + b"\n"

    def packets(self):
        return [
            line.split(maxsplit=2)[2]
            for call in self.port.write.call_args_list
            for line in call.args[0].decode().splitlines()
            if line.startswith("N ")
        ]

    def run_bench(self, *commands, status=0):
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

    def test_invalid_sketch_stops_before_opening(self):
        self.sketch.read_text.return_value = _SKETCH.replace("1380", "1499")
        self.assertEqual(bench.main(), 1)
        self.serial.Serial.assert_not_called()

    def test_unavailable_port(self):
        self.serial.Serial.side_effect = OSError("busy")
        self.assertEqual(bench.main(), 1)
        self.read.assert_not_called()

    def test_unarmed_firmware_never_receives_motion(self):
        self.port.read.return_value = b"E 1\n"
        self.port.read.side_effect = None
        self.run_bench("c", status=1)
        self.assertEqual(set(self.packets()), {"S 0 0"})
        self.read.assert_not_called()

    def test_only_stop_until_explicit_center(self):
        self.run_bench("r", "u", "mark pan", "c r", "show", "q")
        self.assertEqual(self.serial.Serial.call_args.args, ("/dev/cu.neck",))
        self.assertEqual(self.packets(), ["S 0 0"])
        self.assertNotIn("pan =", self.output.getvalue())

    def test_handshake_heartbeats_and_hold_for_each_motion(self):
        self.run_bench("c", "r", "fine", "l", "u", "normal", "d", "bad", "q")
        expected = ["S 0 0"]
        for move in ("C 0 0", "M 100 0", "M -50 0", "M 0 -50", "M 0 100"):
            expected.extend(["S 0 0", move])
            expected.extend(["H 0 0"] * (30 if move.startswith("C") else 5))
            expected.append("S 0 0")
        self.assertEqual(self.packets(), expected)
        self.assertEqual(self.port.reset_input_buffer.call_count, 6)

    def test_steps_clip_at_limit_and_do_not_repeat(self):
        self.run_bench("c", "fine", "l", "normal", *(["l"] * 12), "q")
        moves = [p for p in self.packets() if p.startswith("M")]
        self.assertEqual(moves, ["M -50 0", *(["M -100 0"] * 9), "M -50 0"])
        self.assertIn("PAN 1380 мкс", self.output.getvalue())

    def test_physical_marks_recompute_inversion_and_custom_center(self):
        self.run_bench(
            "c",
            "l",
            "mark right",
            "r",
            "fine",
            "r",
            "mark pan",
            "normal",
            "r",
            "mark left",
            "c",
            "mark tilt",
            "u",
            "mark up",
            "c",
            "d",
            "mark down",
            "show",
            "q",
        )
        output = self.output.getvalue()
        self.assertIn("PAN = {1488, 1505, 1515, true};", output)
        self.assertIn("TILT = {1490, 1500, 1514, true};", output)

    def test_incomplete_or_inconsistent_marks_do_not_produce_constants(self):
        self.run_bench("c", "mark pan", "mark left", "r", "mark right", "q")
        self.assertNotIn("constexpr", self.output.getvalue())

    def test_lost_move_ack_aborts_without_replay(self):
        def lose_move(size):
            if b" M " in self.port.write.call_args.args[0]:
                return b""
            return self.ack(size)

        self.port.read.side_effect = lose_move
        self.run_bench("c", "r", "l", status=1)
        self.assertEqual(self.packets()[-2:], ["M 100 0", "S 0 0"])

    def test_interruption_during_motion_attempts_hold(self):
        self.sleep.side_effect = [None, KeyboardInterrupt]
        self.run_bench("c", status=130)
        self.assertEqual(self.packets()[-2:], ["C 0 0", "S 0 0"])

    def test_disconnected_heartbeat_ends_the_session(self):
        def disconnect(size):
            if b" H " in self.port.write.call_args.args[0]:
                raise OSError("disconnected")
            return self.ack(size)

        self.port.read.side_effect = disconnect
        self.run_bench("c", "r", status=1)
        self.assertEqual(self.packets()[-3:], ["C 0 0", "H 0 0", "S 0 0"])

    def test_eof_closes_without_moving(self):
        self.run_bench(EOFError)
        self.assertEqual(self.packets(), ["S 0 0"])
