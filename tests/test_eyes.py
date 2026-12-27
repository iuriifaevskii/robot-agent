"""Local hardware boundaries, with no speech models, USB boards or API calls."""

import sys
import unittest
from queue import Queue
from threading import Event
from unittest.mock import Mock, patch

from robot_agent import eyes
from robot_agent.duplex import DuplexVoice
from robot_agent.eyes import Eye, eye_session
from robot_agent.interrupt import Interrupted
from robot_agent.voice import VoiceError


class EyeTests(unittest.TestCase):
    def setUp(self):
        self.serial = Mock()
        self.report = Mock()
        self.enterContext(patch.dict(sys.modules, serial=self.serial))
        self.enterContext(patch.object(eyes, "_RETRY", 0.02))

    def test_disabled_missing_and_aliased_devices_leave_the_mouth_alone(self):
        with eye_session("", "mouth", self.report) as show:
            show(Eye.SPEAKING)
        self.report.assert_not_called()
        with (
            patch.dict(sys.modules, serial=None),
            eye_session("eyes", "mouth", self.report) as show,
        ):
            show(Eye.PROCESSING)
        self.report.assert_called_once()
        conflict = Event()
        with eye_session("/dev/tty.usb1", "/dev/cu.usb1", lambda _: conflict.set()):
            self.assertTrue(conflict.wait(1))
        self.serial.Serial.assert_not_called()

    def test_heartbeat_and_idle_shutdown_on_usb_and_uart(self):
        self.enterContext(patch.object(eyes, "_HEARTBEAT", 0.03))
        for device in ("/dev/cu.usb2", "/dev/ttyAMA2"):
            with self.subTest(device=device):
                packets = Queue()
                port = Mock()
                self.serial.Serial.return_value = port

                def write(data, out=packets):
                    if data == b"S\n":
                        out.put(data)
                    return len(data)

                port.write.side_effect = write
                with eye_session(device, "/dev/ttyAMA0", self.report) as show:
                    show(Eye.SPEAKING)
                    # Wait for the first speaking packet and its heartbeat.
                    for _ in range(2):
                        self.assertEqual(packets.get(timeout=1), b"S\n")
                self.assertEqual(port.write.call_args.args, (b"I\n",))
                port.close.assert_called_once()
                self.serial.Serial.assert_called_with(
                    device, baudrate=115200, timeout=0, write_timeout=0.1
                )
        self.report.assert_not_called()

    def test_unplug_drops_stale_speaking_and_reconnects_to_current_pose(self):
        writing, release, resumed = Event(), Event(), Event()

        def unplug(_packet):
            writing.set()
            release.wait(timeout=2)
            raise OSError("unplugged")

        def write(packet):
            if packet == b"Z\n":
                resumed.set()
            return len(packet)

        first, second = Mock(), Mock()
        first.write.side_effect = unplug
        second.write.side_effect = write
        self.serial.Serial.side_effect = [first, OSError("offline"), second]
        with eye_session("eyes", "mouth", self.report) as show:
            self.assertTrue(writing.wait(1))
            show(Eye.SPEAKING)
            show(Eye.LISTENING)
            show(Eye.STANDBY)
            release.set()
            self.assertTrue(resumed.wait(1))
        self.assertEqual(second.write.call_args_list[0].args, (b"Z\n",))
        first.close.assert_called_once()
        second.close.assert_called_once()
        self.report.assert_called_once()

    def test_reactions_expire_without_replaying_an_interrupted_pose(self):
        display = eyes._Display()
        clock = self.enterContext(patch.object(eyes, "time"))
        clock.monotonic.return_value = 10
        display(Eye.SPEAKING)
        display(Eye.ERROR)
        display(Eye.LISTENING)
        self.assertEqual(display._packet()[0], b"E\n")
        clock.monotonic.return_value = 11
        self.assertEqual(display._packet()[0], b"L\n")
        display(Eye.HAPPY)
        self.assertEqual(display._packet()[0], b"H\n")
        display(Eye.STANDBY)
        self.assertEqual(display._packet()[0], b"Z\n")

    def test_gaze_uses_the_eye_worker_and_clears_on_exit(self):
        writes = Queue()
        port = self.serial.Serial.return_value

        def write(data):
            if b"G" in data:
                writes.put(data)
            return len(data)

        port.write.side_effect = write
        with eye_session("eyes", "mouth", self.report) as show:
            show(Eye.LISTENING)
            show.gaze(1.0, -1.0)
            self.assertEqual(writes.get(timeout=1), b"L\nG+99-99\n")
        self.assertEqual(port.write.call_args_list[-2].args, (b"G+00+00\n",))
        self.assertEqual(port.write.call_args.args, (b"I\n",))

    def test_gaze_releases_on_center_invalid_input_standby_and_expiry(self):
        display = eyes._Display()
        clock = self.enterContext(patch.object(eyes, "time"))
        clock.monotonic.return_value = 10
        display(Eye.SPEAKING)
        display.gaze(-1, 0)
        self.assertEqual(display._packet()[0], b"S\nG-99+00\n")
        for x in (0, 1.01, float("nan")):
            display.gaze(0, 1)
            display.gaze(x, 0)
            self.assertEqual(display._packet()[0], b"S\nG+00+00\n")
        display.gaze(1, 0)
        display(Eye.STANDBY)
        display.gaze(-1, 0)
        self.assertEqual(display._packet()[0], b"Z\n")
        display(Eye.PROCESSING)
        self.assertEqual(display._packet()[0], b"P\n")
        display.gaze(0, 1)
        clock.monotonic.return_value = 11
        self.assertEqual(display._packet()[0], b"P\n")

    def test_wake_capture_and_synthesis_never_claim_playback(self):
        capture = Mock()
        capture.blocked.return_value = False
        capture.gate.may_be_echo.return_value = False
        capture.next_clip.side_effect = [b"wake", b"speech"]
        engine = Mock()
        engine.transcribe_pcm.side_effect = ["Robot", "hello"]
        voice = DuplexVoice(engine, capture, None)
        states = []
        voice.eyes = states.append
        self.assertEqual(voice.listen_for_check(None, "Robot"), "Robot")
        self.assertEqual(states, [Eye.STANDBY])
        self.assertEqual(voice.listen(10), "hello")
        self.assertEqual(states[-2:], [Eye.LISTENING, Eye.PROCESSING])
        voice.prepare = Mock(side_effect=[Interrupted, VoiceError("failed")])
        with patch.dict(sys.modules, sounddevice=Mock()):
            with self.assertRaises(Interrupted):
                voice.speak("cancel")
            self.assertEqual(states[-1], Eye.LISTENING)
            with self.assertRaises(VoiceError):
                voice.speak("error")
            self.assertEqual(states[-1], Eye.ERROR)
        self.assertNotIn(Eye.SPEAKING, states)
