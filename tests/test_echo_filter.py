"""Repeatable speaker bleed and independent speech, without opening a device."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from robot_agent.detection import FRAME, Detection, SpeakerReference, pcm_samples
from robot_agent.duplex import Capture
from robot_agent.voice import SAMPLE_RATE


def _room(delay):
    """Band-limited playback, four reflections, a diffuse tail and changing gain."""
    rng = np.random.default_rng(171)
    size = FRAME * 135
    source = np.convolve(rng.normal(size=size), np.hanning(8), "same")
    output = (source * 2500).clip(-32768, 32767).astype("<i2")
    taps = rng.normal(size=1600) * np.exp(-np.arange(1600) / 360)
    taps *= 0.45 / np.linalg.norm(taps)
    taps[[0, 49, 124, 354, 490]] = [1, -0.4, 0.32, 0.28, -0.2]
    echo = np.pad(np.convolve(output, taps)[: size - delay], (delay, 0))
    echo *= 0.55 * (1 + 0.3 * np.sin(np.arange(size) / 2800))
    person = rng.normal(size=12 * FRAME) * 2600
    mic = echo.copy()
    mic[-person.size :] += person
    return output, echo, person, mic.clip(-32768, 32767).astype("<i2")


class EchoFilterTests(TestCase):
    def test_reflections_do_not_pause_playback_but_a_person_does(self):
        for delay_ms in (120, 325):
            with self.subTest(delay_ms=delay_ms):
                self._play(delay_ms * SAMPLE_RATE // 1000)

    def _play(self, delay):
        output, echo, person, mic = _room(delay)
        cleaned = []

        def score(samples):
            cleaned.append(samples)
            return float(np.sqrt(np.mean(samples**2)) > 0.02)

        capture = Capture(Detection(), score)
        capture.gate.begin()
        capture.gate.audible_until = mic.size / SAMPLE_RATE
        cursor = 0
        start = mic.size - person.size
        with patch("robot_agent.detection.time.monotonic") as clock:
            for end in range(FRAME, mic.size + 1, FRAME):
                clock.return_value = end / SAMPLE_RATE
                while cursor < end:
                    capture.reference.submit(output[cursor : cursor + 400].tobytes())
                    cursor += 400  # 25 ms output windows, 32 ms microphone frames
                pcm = mic[end - FRAME : end].tobytes()
                capture.process((end - FRAME) / SAMPLE_RATE, pcm)
                if end == start:
                    self.assertEqual(capture.stats.pauses, 0)
        self.assertEqual(capture.stats.pauses, 1)
        self.assertEqual(capture.started, start / SAMPLE_RATE)
        signal = np.concatenate(cleaned) * 32768
        # After adaptation remove at least 90% of echo power. During overlap
        # retain the independent voice, even if the echo is louder.
        settled = slice(60 * FRAME, start)
        echo_power = np.mean(echo[settled] ** 2)
        self.assertLess(np.mean(signal[settled] ** 2), 0.1 * echo_power)
        self.assertGreater(signal[start:] @ person, 0.9 * (person @ person))

    def test_quiet_interruption_survives_a_louder_direct_echo(self):
        rng = np.random.default_rng(8)
        pcm = rng.integers(-8000, 8000, 2 * FRAME, dtype=np.int16).tobytes()
        reference = SpeakerReference()
        reference.submit(pcm)
        person = rng.normal(size=FRAME).astype(np.float32) * 0.005
        cleaned = reference.clean(pcm_samples(pcm)[FRAME:] * 0.5 + person)
        self.assertEqual(cleaned.dtype, np.float32)
        self.assertLess(np.linalg.norm(cleaned - person), 0.15 * np.linalg.norm(person))

    def test_echo_tail_expires_and_cannot_reappear_after_a_playback_gap(self):
        pcm = np.arange(FRAME, dtype="<i2").tobytes()
        mic = pcm_samples(pcm)
        reference = SpeakerReference()
        with patch("robot_agent.detection.time.monotonic") as clock:
            clock.return_value = 1.0
            reference.submit(pcm)
            clock.return_value = 1.2
            self.assertLess(np.linalg.norm(reference.clean(mic)), 1e-5)
            clock.return_value = 1.5
            self.assertIs(reference.clean(mic), mic)
            reference.submit(bytes(len(pcm)))
            self.assertIs(reference.clean(mic), mic)
