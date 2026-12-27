"""Exercise the controller without a serial device, camera or speech provider."""

import sys
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent import neck
from robot_agent.objects import Box


def box(x, y):
    return Box(x - 0.04, y - 0.04, x + 0.04, y + 0.04)


class NeckTests(TestCase):
    def setUp(self):
        self.clock = self.enterContext(patch.object(neck, "monotonic", return_value=10))
        self.port = Mock()
        self.report = Mock()
        self.packets = []

        def write(data):
            self.packets.append(data)
            return len(data)

        def acknowledge(_size):
            return b"A " + self.packets[-1].split()[1] + b"\n"

        self.port.write.side_effect = write
        self.port.read.side_effect = acknowledge
        self.link = neck.Link(self.port, self.report)
        self.capture = Mock(failed=Event(), utterance=None)
        self.capture.transcribing = False
        self.watch = Mock(owner="speaker")
        self.gaze = Mock()
        self.head = neck.Neck(self.link, self.watch, self.capture, self.gaze)
        self.face()

    def face(self, x=0.5, y=0.5):
        self.watch.neck_target.return_value = self.clock(), box(x, y)

    def actions(self):
        return [p.split(maxsplit=2)[2].strip() for p in self.packets if b" H " not in p]

    def sample(self, x, y, elapsed=0.25):
        self.clock.return_value += elapsed
        self.face(x, y)
        self.head._tick()

    def test_eyes_lead_and_axes_stop_independently_without_jitter(self):
        self.link.start()
        self.sample(0.6, 0.4)
        self.sample(0.1, 0.7)
        x, y = self.gaze.call_args.args
        self.assertEqual(x, -1.0)
        self.assertAlmostEqual(y, 0.8)
        self.clock.return_value += 0.25
        self.head._tick()  # Same camera sample cannot confirm movement.
        self.assertEqual(self.actions(), [b"S 0 0"])
        self.sample(0.1, 0.7)
        self.head._tick()
        self.assertEqual(self.actions(), [b"S 0 0", b"M -100 70"])
        self.sample(0.4, 0.55)
        self.assertEqual(self.actions()[-1], b"M -35 0")
        self.sample(0.5, 0.5)
        self.gaze.assert_called_with(0.0, 0.0)
        self.sample(0.6, 0.4)
        self.assertEqual(self.actions()[-2:], [b"M -35 0", b"S 0 0"])

    def test_exact_inner_edges_stop_both_axes(self):
        self.sample(0.2, 0.8)
        self.sample(0.2, 0.8)
        self.sample(0.43, 0.56)
        self.assertEqual(self.actions(), [b"M -100 100", b"S 0 0"])

    def test_failed_neck_handshake_keeps_stop_and_resume_for_eyes(self):
        self.port.read.return_value = b""
        self.port.read.side_effect = None
        self.assertFalse(self.link.start())
        self.packets.clear()
        self.head.stop()
        self.sample(0.8, 0.5)
        self.gaze.assert_called_with(0.0, 0.0)
        self.assertNotEqual(self.head.command("follow"), neck.UNAVAILABLE)
        self.sample(0.8, 0.5)
        self.sample(0.8, 0.5)
        self.gaze.assert_called_with(1.0, 0.0)
        self.assertEqual(self.head.command("left"), neck.UNAVAILABLE)
        self.assertFalse(self.packets)

    def test_reversal_or_gap_requires_new_evidence(self):
        self.sample(0.2, 0.5)
        self.sample(0.8, 0.5)
        self.sample(0.8, 0.5, elapsed=0.1)
        self.sample(0.8, 0.5, elapsed=0.8)
        self.assertEqual(self.actions(), [])
        self.sample(0.8, 0.5)
        self.sample(0.1, 0.5)
        self.assertEqual(self.actions(), [b"M 100 0", b"S 0 0"])
        self.sample(0.1, 0.5)
        self.assertEqual(self.actions()[-1], b"M -100 0")

    def test_short_speech_holds_through_transcription_until_stop_is_processed(self):
        self.face(0.9, 0.5)
        self.capture.utterance = Mock(started=self.clock(), quiet=0)
        self.head._tick()
        self.capture.utterance = None
        self.capture.transcribing = True
        self.head._tick()
        self.capture.transcribing = False
        self.head.stop()
        self.head._tick()
        self.assertEqual(self.actions(), [b"S 0 0", b"S 0 0"])

    def test_capture_can_switch_to_recognition_during_a_tracking_tick(self):
        class Handoff:
            failed = Event()
            transcribing = False

            @property
            def utterance(self):
                self.transcribing = True
                return None

        self.head.capture = Handoff()
        self.face(0.9, 0.5)
        self.head._tick()
        self.assertEqual(self.actions(), [b"S 0 0"])

    def test_long_speech_allows_fresh_face_updates_until_a_clip_is_pending(self):
        self.capture.utterance = Mock(started=self.clock(), quiet=0)
        self.head._tick()
        self.clock.return_value += 1.1
        self.face(0.9, 0.5)
        self.head._tick()
        self.sample(0.9, 0.5)
        self.capture.utterance.quiet = 1
        self.clock.return_value += 0.2
        self.face(0.5, 0.1)
        self.head._tick()
        self.assertEqual(self.actions(), [b"S 0 0", b"M 100 0", b"S 0 0"])

    def test_manual_priority_stop_and_explicit_resume(self):
        self.face(0.9, 0.5)
        self.head.command("up")
        self.head._tick()
        self.assertEqual(self.actions(), [b"M 0 -100"])
        self.clock.return_value += 3.1
        self.face(0.9, 0.5)
        self.head._tick()
        self.assertEqual(self.actions()[-1], b"M 0 -100")
        self.sample(0.9, 0.5)
        self.assertEqual(self.actions()[-1], b"M 100 0")
        self.head.stop()
        self.clock.return_value += 1
        self.face(0.5, 0.1)
        self.head._tick()
        self.assertEqual(self.actions()[-1], b"S 0 0")
        self.head.command("follow")
        self.head._tick()
        self.sample(0.5, 0.1)
        self.assertEqual(self.actions()[-1], b"S 0 0")
        self.sample(0.5, 0.1)
        self.assertEqual(self.actions()[-1], b"M 0 -100")

    def test_interrupt_stale_frame_owner_change_and_microphone_failure_abort(self):
        for cause in ("speech", "stale", "owner", "mic", "missing"):
            with self.subTest(cause=cause):
                self.watch.owner = "speaker"
                self.capture.failed.clear()
                self.capture.utterance = None
                self.face()
                self.head.command("center")
                if cause == "speech":
                    self.capture.utterance = Mock(started=self.clock())
                elif cause == "stale":
                    self.clock.return_value += 0.8
                elif cause == "owner":
                    self.watch.owner = "bystander"
                elif cause == "mic":
                    self.capture.failed.set()
                else:
                    self.watch.neck_target.return_value = None
                self.head._tick()
                self.assertEqual(self.actions()[-2:], [b"C 0 0", b"S 0 0"])

    def test_object_burst_cancels_motion_and_only_the_eyes_look_down(self):
        self.sample(0.9, 0.5)
        with self.head.still():
            self.sample(0.9, 0.5)
            self.sample(0.9, 0.5)
            self.head.look_at_item((self.clock(), box(0.5, 0.9)))
        self.gaze.assert_called_with(0.0, 1.0)
        self.sample(0.5, 0.5)
        self.gaze.assert_called_with(0.0, 1.0)
        self.sample(0.2, 0.5, elapsed=0.55)
        self.gaze.assert_called_with(-1.0, 0.0)
        self.assertEqual(self.actions(), [b"S 0 0"])
        self.sample(0.2, 0.5)
        self.assertEqual(self.actions()[-1], b"M -100 0")

    def test_eyes_alone_clear_on_stale_frame_stop_and_exit(self):
        head = neck.Neck(None, self.watch, self.capture, self.gaze)
        self.face(0.9, 0.5)
        head._tick()
        self.gaze.assert_called_with(1.0, 0.0)
        self.assertEqual(head.command("left"), neck.UNAVAILABLE)
        self.clock.return_value += 1
        head._tick()
        self.gaze.assert_called_with(0.0, 0.0)
        self.face()
        head.look_at_item((10, box(0.2, 0.2)))
        self.gaze.assert_called_with(0.0, 0.0)
        head.look_at_item((11, box(0.2, 0.2)))
        self.gaze.assert_called_with(-1.0, -1.0)
        head.stop()
        head.look_at_item((11, box(0.8, 0.8)))
        head._tick()
        self.gaze.assert_called_with(0.0, 0.0)
        head.command("follow")
        self.face(0.2, 0.5)
        head._tick()
        self.gaze.assert_called_with(-1.0, 0.0)
        head.__exit__()
        self.gaze.assert_called_with(0.0, 0.0)
        self.assertFalse(self.packets)

    def test_lost_owner_clears_gaze_and_pending_correction(self):
        self.sample(0.9, 0.5)
        self.head.look_at_item((self.clock(), box(0.1, 0.5)))
        self.watch.owner = "other"
        self.sample(0.9, 0.5)
        self.gaze.assert_called_with(0.0, 0.0)
        self.watch.owner = "speaker"
        self.sample(0.9, 0.5)
        self.gaze.assert_called_with(1.0, 0.0)
        self.assertEqual(self.actions(), [b"S 0 0"])

    def test_link_failure_never_retries_uncertain_move(self):
        for reply in (b"", b"A 4\n", b"E 3\n", OSError("unplugged")):
            with self.subTest(reply=reply):
                self.packets.clear()
                self.port.read.side_effect = [reply]
                link = neck.Link(self.port, self.report)
                link.sequence = 3
                self.assertFalse(link.send("M", 0, 25))
                self.assertFalse(link.send("M", 0, 25))
                self.assertFalse(link.start())
                self.assertEqual(self.packets, [b"N 3 M 0 25\n", b"!\nN 4 S 0 0\n"])

    def test_disabled_missing_conflicting_and_unavailable_ports(self):
        serial = Mock()
        self.enterContext(patch.dict(sys.modules, serial=serial))
        displays = ("/dev/ttyAMA0", "/dev/cu.usb2")
        for name in ("", "/dev/ttyAMA0", "/dev/tty.usb2"):
            with neck.neck_session(name, displays, self.report) as link:
                self.assertIsNone(link)
        serial.Serial.assert_not_called()
        serial.Serial.side_effect = OSError("unplugged")
        with neck.neck_session("neck", displays, self.report) as link:
            self.assertIsNone(link)
        with (
            patch.dict(sys.modules, serial=None),
            neck.neck_session("neck", displays, self.report) as link,
        ):
            self.assertIsNone(link)

    def test_standby_never_moves_and_encounter_closes_with_stop(self):
        serial = Mock()
        serial.Serial.return_value = self.port
        with (
            patch.dict(sys.modules, serial=serial),
            neck.neck_session("/dev/ttyAMA4", ("", ""), self.report) as link,
        ):
            self.assertFalse(self.packets)
            with neck.Neck(link, self.watch, self.capture) as head:
                head.command("left")
            self.assertEqual(head.command("right"), neck.UNAVAILABLE)
        self.port.close.assert_called_once()
        self.assertEqual(self.actions(), [b"S 0 0", b"M -100 0", b"S 0 0"])
