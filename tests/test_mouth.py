"""Speech and serial timing tests with a simulated output device clock."""

import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from robot_agent import mouth
from robot_agent.duplex import DuplexVoice
from robot_agent.voice import VoiceError


class Clock:
    def __init__(self):
        self.now = 10.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeAudio:
    class CallbackStop(Exception):
        pass

    class PortAudioError(Exception):
        pass

    def __init__(self, clock):
        self.clock = clock
        self.streams = []
        self.has_dac_times = True

    def check_output_settings(self, **_settings):
        pass

    def RawOutputStream(self, **settings):
        stream = BufferedSpeaker(self, settings)
        self.streams.append(stream)
        return stream


class BufferedSpeaker:
    """Queue the whole clip ahead of the speaker, like a high-latency device."""

    latency = 0.1

    def __init__(self, audio, settings):
        self.audio = audio
        self.settings = settings
        self.pcm = bytearray()
        self.closed = False
        self.active = False

    @property
    def time(self):
        return self.audio.clock.now

    def start(self):
        self.active = True
        position = 0
        for frames in (11, 23, 17, 29):
            buffer = bytearray(frames * 2 * self.settings["channels"])
            now = self.time + position / self.settings["samplerate"]
            dac_time = now + self.latency if self.audio.has_dac_times else 0
            timing = SimpleNamespace(
                currentTime=now,
                outputBufferDacTime=dac_time,
            )
            try:
                self.settings["callback"](buffer, frames, timing, None)
            except self.audio.CallbackStop:
                self.pcm.extend(buffer)
                return
            self.pcm.extend(buffer)
            position += frames
        raise AssertionError("Clip exceeded the fake device buffer.")

    def stop(self):
        self.active = False

    def abort(self):
        self.active = False

    def close(self):
        self.closed = True


def speech_wav(path):
    # 25 ms silence, 25 ms quiet stereo in opposite phase, 7 ms loud.
    samples = [(0, 0)] * 25 + [(1024, -1024)] * 25 + [(20000, -20000)] * 7
    pcm = b"".join(struct.pack("<hh", *pair) for pair in samples)
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, 1000, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    return pcm


class MouthTests(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.audio = FakeAudio(self.clock)
        self.report = Mock()
        self.port = Mock()
        self.packets = []

        def write(packet):
            self.packets.append((self.clock.now, packet))
            return len(packet)

        self.port.write.side_effect = write
        self.serial = Mock()
        self.serial.Serial.return_value = self.port
        self.serial.SerialTimeoutException = type("SerialTimeout", (OSError,), {})
        self.enterContext(patch.object(mouth, "time", self.clock))
        self.enterContext(
            patch.dict(sys.modules, serial=self.serial, sounddevice=self.audio)
        )
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "reply.wav"
        self.pcm = speech_wav(self.path)

    def test_hands_free_reopens_late_usb_by_id_before_playback(self):
        self.serial.Serial.side_effect = [OSError("not ready"), self.port]
        with mouth.mouth_player("/dev/serial/by-id/uno", self.report) as player:
            duplex = DuplexVoice(None, Mock(), player)
            duplex.prepare = Mock(return_value=mouth._read_clip(self.path))
            duplex.play = Mock()
            duplex.speak("hello")
            self.assertEqual(self.packets, [(12, b"\nS\n")])
            duplex.play.assert_called_once()
            self.port.write.side_effect = OSError("unplugged")
            player.send(mouth.STOP)
            self.serial.Serial.side_effect = OSError("offline")
            duplex.speak("still speaking")
            self.assertEqual(duplex.play.call_count, 2)
            self.assertEqual(self.serial.Serial.call_count, 3)

    def test_both_transports_sync_levels_to_output_and_keep_the_port_for_replay(self):
        for port in ("/dev/cu.usbmodem101", "/dev/ttyAMA0"):
            with self.subTest(port=port):
                self.serial.reset_mock()
                self.packets.clear()
                self.clock.now = 10
                with mouth.mouth_playback(port, self.report) as play:
                    origin = self.clock.now
                    self.assertEqual(origin, 12 if port.startswith("/dev/cu.") else 10)
                    self.assertEqual(self.packets, [(origin, b"\nS\n")])
                    self.packets.clear()
                    play(self.path)
                    self.assertEqual(
                        [p for _, p in self.packets],
                        [b"!\n0\n", b"!\n115\n", b"!\n255\n", b"!\nS\n"],
                    )
                    for (t, _), offset in zip(
                        self.packets, (0.100, 0.125, 0.150, 0.157), strict=True
                    ):
                        self.assertAlmostEqual(t - origin, offset)
                    rendered = self.audio.streams[-1].pcm
                    self.assertEqual(rendered[: len(self.pcm)], self.pcm)
                    self.assertFalse(any(rendered[len(self.pcm) :]))
                    play(self.path)
                self.serial.Serial.assert_called_once_with(
                    port, baudrate=115200, timeout=0, write_timeout=0.1
                )
                self.port.close.assert_called_once()
                self.assertTrue(self.audio.streams[-1].closed)

    def test_fixed_rate_speaker_uses_converted_pcm_for_both_outputs(self):
        self.audio.check_output_settings = Mock(side_effect=self.audio.PortAudioError())
        self.audio.query_devices = Mock(
            return_value={"default_samplerate": 2000, "max_output_channels": 2}
        )
        converted_paths = []

        def convert(args, **_options):
            self.assertEqual(args[2:8], ["-r", "2000", "-c", "2", "-b", "16"])
            path = Path(args[-1])
            converted_paths.append(path)
            with wave.open(str(path), "wb") as wav:
                wav.setparams((2, 2, 2000, 0, "NONE", "not compressed"))
                wav.writeframes(bytes(4 * 50))

        with (
            patch.object(mouth.subprocess, "run", side_effect=convert),
            mouth.mouth_playback("/dev/ttyAMA0", self.report) as play,
        ):
            play(self.path)
        self.assertEqual(self.audio.streams[0].settings["samplerate"], 2000)
        self.assertEqual(
            [p for _, p in self.packets],
            [b"\nS\n", b"!\n0\n", b"!\nS\n"],
        )
        self.assertFalse(converted_paths[0].exists())

    def test_device_without_dac_timestamp_uses_its_reported_latency(self):
        self.audio.has_dac_times = False
        with mouth.mouth_playback("/dev/ttyAMA0", self.report) as play:
            play(self.path)
        self.assertAlmostEqual(self.packets[1][0], 10.1)

    def test_disabled_missing_dependency_and_missing_port_use_ordinary_audio(self):
        with patch.object(mouth, "play_wav") as ordinary:
            with mouth.mouth_playback("", self.report) as play:
                play(self.path)
            self.serial.Serial.assert_not_called()
            self.report.assert_not_called()
            with (
                patch.dict(sys.modules, {"sounddevice": None}),
                mouth.mouth_playback("/dev/ttyAMA0", self.report) as play,
            ):
                play(self.path)
            self.serial.Serial.side_effect = OSError("port busy")
            with mouth.mouth_playback("/dev/ttyAMA0", self.report) as play:
                play(self.path)
            self.assertEqual(ordinary.call_count, 3)
            self.assertEqual(self.report.call_count, 3)
            self.assertFalse(self.audio.streams)

    def test_output_open_failure_falls_back_before_any_audio_is_played(self):
        self.audio.RawOutputStream = Mock(side_effect=self.audio.PortAudioError())
        with (
            patch.object(mouth, "play_wav") as ordinary,
            mouth.mouth_playback("/dev/ttyAMA0", self.report) as play,
        ):
            play(self.path)
            ordinary.assert_called_once_with(self.path)
        self.report.assert_called_once()
        self.assertEqual([p for _, p in self.packets], [b"\nS\n"])

    def test_write_timeout_skips_one_level_and_keeps_the_mouth_connected(self):
        timeouts = [self.serial.SerialTimeoutException("slow")]
        original = self.port.write.side_effect

        def write(packet):
            if packet == b"!\n115\n" and timeouts:
                raise timeouts.pop()
            return original(packet)

        self.port.write.side_effect = write
        with (
            patch.object(mouth, "play_wav") as ordinary,
            mouth.mouth_playback("/dev/ttyAMA0", self.report) as play,
        ):
            play(self.path)
            play(self.path)
        sent = [p for _, p in self.packets]
        self.assertEqual(sent.count(b"!\n115\n"), 1)
        self.assertEqual(sent.count(b"!\n255\n"), 2)
        self.assertEqual(sent.count(b"!\nS\n"), 2)
        ordinary.assert_not_called()
        self.report.assert_not_called()
        self.assertEqual(self.serial.Serial.call_count, 1)

    def test_unplug_finishes_this_audio_and_next_reply_reopens_the_port(self):
        with (
            patch.object(mouth, "play_wav") as ordinary,
            mouth.mouth_playback("/dev/ttyAMA0", self.report) as play,
        ):
            original = self.port.write.side_effect
            self.port.write.side_effect = OSError("unplugged")
            play(self.path)
            self.assertEqual(self.audio.streams[0].pcm[: len(self.pcm)], self.pcm)
            self.assertTrue(self.audio.streams[0].closed)
            self.assertEqual(self.report.call_count, 1)
            self.port.write.side_effect = original
            self.packets.clear()
            play(self.path)
            ordinary.assert_not_called()
            self.assertEqual(
                [p for _, p in self.packets],
                [b"\nS\n", b"!\n0\n", b"!\n115\n", b"!\n255\n", b"!\nS\n"],
            )
        self.assertEqual(self.serial.Serial.call_count, 2)
        self.assertEqual(self.report.call_count, 1)

    def test_unplug_with_unavailable_port_uses_sox_and_keeps_retrying(self):
        with (
            patch.object(mouth, "play_wav") as ordinary,
            mouth.mouth_playback("/dev/ttyAMA0", self.report) as play,
        ):
            self.port.write.side_effect = OSError("unplugged")
            play(self.path)
            self.serial.Serial.side_effect = OSError("gone")
            play(self.path)
            ordinary.assert_called_once_with(self.path)
            self.serial.Serial.side_effect = None
            self.port.write.side_effect = lambda packet: len(packet)
            play(self.path)
            ordinary.assert_called_once()
        self.assertEqual(self.serial.Serial.call_count, 3)

    def test_cancel_and_audio_failure_stop_the_mouth_without_replaying(self):
        for failure in (KeyboardInterrupt(), self.audio.PortAudioError("output lost")):
            with (
                self.subTest(failure=type(failure)),
                patch.object(mouth, "play_wav") as ordinary,
            ):
                self.packets.clear()
                with (
                    mouth.mouth_playback("/dev/ttyAMA0", self.report) as play,
                    patch.object(self.clock, "sleep", side_effect=failure),
                    self.assertRaises((KeyboardInterrupt, VoiceError)),
                ):
                    play(self.path)
                self.assertEqual([p for _, p in self.packets], [b"\nS\n", b"!\nS\n"])
                self.assertTrue(self.audio.streams[-1].closed)
                ordinary.assert_not_called()

    def test_manual_voice_recovers_after_mouth_is_absent_at_startup(self):
        offline = OSError("offline")
        self.serial.Serial.side_effect = [offline, offline, self.port]
        with (
            patch.object(mouth, "play_wav") as ordinary,
            mouth.mouth_playback("/dev/ttyAMA0", self.report) as play,
        ):
            play(self.path)
            play(self.path)
        ordinary.assert_called_once_with(self.path)
        self.assertEqual(self.serial.Serial.call_count, 3)
        self.assertEqual(
            [packet for _, packet in self.packets],
            [b"\nS\n", b"!\n0\n", b"!\n115\n", b"!\n255\n", b"!\nS\n"],
        )

    def test_speaker_open_failure_leaves_gate_idle(self):
        from robot_agent.audio_routing import AudioRoute
        from robot_agent.duplex import Gate

        gate = Gate()
        capture = SimpleNamespace(
            gate=gate, cancelled=lambda: False, route=AudioRoute()
        )
        duplex = DuplexVoice(None, capture, None)
        self.audio.RawOutputStream = Mock(side_effect=self.audio.PortAudioError())
        with self.assertRaises(self.audio.PortAudioError):
            duplex.play(mouth._read_clip(self.path), self.audio)
        self.assertFalse(gate.playing)
        self.assertFalse(gate.may_be_echo(self.clock.now))
