"""Finished mono clips only. No audio devices, ONNX downloads or accounts."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from robot_agent import speaker
from robot_agent.camera import PreviewError
from robot_agent.detection import Detection
from robot_agent.duplex import Capture, DuplexVoice
from robot_agent.voice import SAMPLE_RATE


def _clip(seconds=3):
    return np.tile([500, -500], int(SAMPLE_RATE * seconds / 2)).astype("<i2").tobytes()


def _scores():
    scores = np.full((1, 180, 7), -12.0)
    scores[:, :, 2] = 0
    return scores


class SpeakerTests(TestCase):
    def setUp(self):
        self.model = speaker.SpeakerModel.__new__(speaker.SpeakerModel)
        self.model.segment = Mock()
        self.model.segment.run.return_value = [_scores()]
        self.model.extractor = Mock()
        self.model.extractor.compute.return_value = [3, 4]

    def test_corresponding_normalized_vectors_and_single_reference(self):
        vector = self.model.sample(_clip())
        self.assertEqual(vector, (0.6, 0.8))
        enrolled = speaker.reference([vector] * 3)
        self.assertTrue(speaker.matches(enrolled, vector))
        self.assertFalse(speaker.matches(enrolled, (0.8, -0.6)))
        self.assertFalse(speaker.matches(enrolled, (1,)))
        with self.assertRaises(speaker.UnclearSpeech):
            speaker.reference([vector, vector, (0.8, -0.6)])
        with self.assertRaises(speaker.UnclearSpeech):
            speaker.reference([vector, vector])

    def test_wake_noise_clipping_and_incomplete_audio_never_reach_embedding(self):
        for pcm in (_clip(0.7), _clip(11), bytes(64000), b"\xff\x7f" * 40000, b"a"):
            with self.assertRaises(speaker.UnclearSpeech):
                self.model.sample(pcm)
        self.model.segment.run.assert_not_called()
        self.model.extractor.compute.assert_not_called()

    def test_mixed_speakers_low_confidence_and_padded_wake_never_match(self):
        for other in (0, 1, 3, 4, 5, 6):
            scores = _scores()
            scores[:, :140, other] = 12
            self.model.segment.run.return_value = [scores]
            with self.subTest(label=other), self.assertRaises(speaker.UnclearSpeech):
                self.model.sample(_clip())
        self.model.segment.run.return_value = [np.zeros((1, 180, 7))]
        with self.assertRaises(speaker.UnclearSpeech):
            self.model.sample(_clip())
        self.model.extractor.compute.assert_not_called()

    def test_ambiguous_second_half_cannot_borrow_a_clean_start(self):
        scores = _scores()
        scores[:, 90:, 1] = -0.01
        self.model.segment.run.return_value = [scores]
        with self.assertRaises(speaker.UnclearSpeech):
            self.model.sample(_clip())
        self.model.extractor.compute.assert_not_called()

    def test_corrupt_model_outputs_cannot_pass_or_expose_details(self):
        self.model.extractor.compute.return_value = [float("nan"), 0]
        with self.assertRaises(PreviewError):
            self.model.sample(_clip())
        self.model.segment.run.side_effect = RuntimeError("sensitive input")
        with self.assertRaises(PreviewError) as error:
            self.model.sample(_clip())
        self.assertNotIn("sensitive", str(error.exception))

    def test_missing_and_modified_weights_fail_before_loading_native_libraries(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "test-model"
            with patch.object(speaker, "WEIGHTS", [(path, "expected")]):
                with self.assertRaises(PreviewError):
                    speaker.SpeakerModel()
                path.write_bytes(b"wrong")
                with self.assertRaises(PreviewError):
                    speaker.SpeakerModel()

    def test_no_stale_or_playback_audio_can_authorize_a_turn(self):
        capture = Capture(Detection(), lambda _: 0)
        engine = Mock()
        engine.transcribe_pcm.return_value = "a real request"
        voice = DuplexVoice(engine, capture, None)
        capture.clips.put_nowait((5, b"clean", capture.active, False))
        self.assertEqual(voice.listen_for_check(), "a real request")
        self.assertEqual(voice.take_sample(), b"clean")
        self.assertIsNone(voice.take_sample())
        capture.gate.audible_until = 10
        capture.clips.put_nowait((9, b"echo", capture.active, False))
        self.assertEqual(voice.listen_for_check(), "a real request")
        self.assertIsNone(voice.take_sample())
        voice.heard = "stop"
        self.assertEqual(voice.listen_for_check(), "stop")
        self.assertIsNone(voice.take_sample())
        capture.clips.put_nowait((12, b"fresh", capture.active, False))
        voice.listen_for_check()
        voice.discard()
        self.assertIsNone(voice.take_sample())
