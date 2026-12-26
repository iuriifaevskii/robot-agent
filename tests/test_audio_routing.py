"""Route real duplex operations through a simulated PortAudio device list."""

import os
import sys
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, call, patch

from robot_agent import duplex, mouth
from robot_agent.audio_routing import AudioRoute
from robot_agent.detection import Detection
from robot_agent.duplex import Capture, DuplexVoice, microphone
from robot_agent.voice import SAMPLE_RATE, VoiceError
from tests.test_mouth import Clock, FakeAudio


def device(index, name, inputs=1, outputs=1):
    return {
        "index": index,
        "name": name,
        "max_input_channels": inputs,
        "max_output_channels": outputs,
    }


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.audio = FakeAudio(Clock())
        self.audio.query_devices = Mock(
            return_value=[
                device(0, "default"),
                device(2, "pulse"),
                device(6, "Desk mic", outputs=0),
                device(7, "Desk speaker", inputs=0),
            ]
        )
        self.audio.check_input_settings = Mock()
        self.audio.RawInputStream = Mock(return_value=nullcontext())
        self.enterContext(patch.dict(sys.modules, sounddevice=self.audio))
        self.enterContext(patch.object(duplex, "Thread"))
        self.enterContext(patch.object(duplex, "Silero"))
        self.pair = self.enterContext(patch("robot_agent.pipewire.check_pair"))

    def test_default_keeps_local_reference_and_skips_external_checks(self):
        with microphone(Detection(), None) as capture:
            self.assertIsNotNone(capture.reference)
            self.assertIsNone(self.audio.RawInputStream.call_args.kwargs["device"])
            self.assertIsNone(capture.route.output(self.audio))
        self.audio.query_devices.assert_not_called()
        self.pair.assert_not_called()

    def test_exact_hardware_names_route_every_replay_without_second_filter(self):
        route = AudioRoute("device", "Desk mic", "Desk speaker")
        with microphone(Detection(), None, route) as capture:
            self.assertIsNone(capture.reference)
            self.assertEqual(self.audio.RawInputStream.call_args.kwargs["device"], 6)
            voice = DuplexVoice(None, capture, None)
            clip = mouth._Clip(memoryview(bytes(40)), 1, SAMPLE_RATE, 20, [0])
            with patch.object(mouth, "time", self.audio.clock):
                voice.play(clip, self.audio)
                voice.play(clip, self.audio)
                self.audio.query_devices.return_value.pop()
                with self.assertRaisesRegex(VoiceError, "output device"):
                    voice.play(clip, self.audio)
            self.assertEqual([s.settings["device"] for s in self.audio.streams], [7, 7])
            self.assertTrue(all(s.closed for s in self.audio.streams))
            self.assertFalse(capture.gate.playing)
        self.pair.assert_not_called()

    def test_ambiguous_missing_or_wrong_direction_never_uses_default(self):
        for source in ("Desk", "Desk speaker", "unplugged"):
            with self.subTest(source=source), self.assertRaises(VoiceError):
                AudioRoute("device", source, "Desk speaker").check(self.audio)
        for aec in ("device", "pipewire", "typo"):
            with self.subTest(aec=aec), self.assertRaises(VoiceError):
                AudioRoute(aec, "Desk mic")
        self.audio.query_devices.return_value.append(device(9, "Desk mic"))
        with self.assertRaisesRegex(VoiceError, "found 2"):
            AudioRoute("local", "Desk mic").check(self.audio)
        self.audio.check_input_settings.side_effect = self.audio.PortAudioError()
        with self.assertRaisesRegex(VoiceError, "16 kHz"):
            AudioRoute("device", "pulse", "pulse").check(self.audio)
        self.audio.RawInputStream.assert_not_called()

    def test_real_pulse_links_checked_with_silence_before_accepting_pcm(self):
        route = AudioRoute("pipewire", "robot_aec_source", "robot_aec_sink")

        def probe(*, device, callback, **_settings):
            self.assertEqual(device, 2)
            # Input from an unverified route must never enter the VAD queue.
            receive = self.audio.RawInputStream.call_args.kwargs["callback"]
            receive(b"old", 1, None, None)
            out = bytearray(b"xx")
            callback(out, 1, None, None)
            self.assertEqual(out, bytes(2))
            return nullcontext()

        self.audio.RawOutputStream = probe
        with microphone(Detection(), None, route) as capture:
            self.assertEqual(self.audio.RawInputStream.call_args.kwargs["device"], 2)
            self.assertTrue(capture.frames.empty())
            self.assertIsNone(capture.reference)
            self.assertEqual(route.output(self.audio), 2)
            names = route.input_device, route.output_device
            self.assertEqual(
                self.pair.call_args_list,
                [
                    call(*names),
                    call(*names, capture=True),
                    call(*names, service_pid=os.getpid()),
                ],
            )
            self.pair.side_effect = VoiceError("disconnected")
            with self.assertRaisesRegex(VoiceError, "disconnected"):
                route.output(self.audio)

    def test_bad_pulse_probe_never_starts_detection(self):
        route = AudioRoute("pipewire", "robot_aec_source", "robot_aec_sink")
        self.audio.RawOutputStream = Mock(return_value=nullcontext())
        self.pair.side_effect = [None, VoiceError("wrong microphone")]
        with (
            self.assertRaisesRegex(VoiceError, "wrong microphone"),
            microphone(Detection(), None, route),
        ):
            self.fail("An unverified route reached the session")
        duplex.Thread.return_value.start.assert_not_called()

    def test_bad_audio_fails_closed_and_counts_discarded_frames(self):
        capture = Capture(Detection(), lambda _: 0)
        capture.receive(b"", 0, None, Mock(input_overflow=True))
        with self.assertRaises(VoiceError):
            capture.cancelled()
        self.assertEqual(capture.stats.dropped_frames, 1)
