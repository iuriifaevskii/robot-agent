"""Exercise the optional offline route without native models or private audio."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent.local_controls import load_controls
from robot_agent.voice import SAMPLE_RATE, TranscriptionError


class LocalControlsTests(TestCase):
    def setUp(self):
        self.model = Path(self.enterContext(TemporaryDirectory()))
        self.vosk = Mock()
        self.enterContext(patch.dict(sys.modules, {"vosk": self.vosk}))
        self.messages = []

    def test_missing_model_or_other_language_leaves_local_fallback_available(self):
        for path, language in ((self.model / "absent", "uk"), (self.model, "en")):
            self.assertIsNone(load_controls(path, language, self.messages.append))
        self.vosk.Model.assert_not_called()
        self.assertEqual(len(self.messages), 2)

    def test_missing_package_or_broken_model_reports_no_private_data(self):
        with patch.dict(sys.modules, {"vosk": None}):
            self.assertIsNone(load_controls(self.model, "uk", self.messages.append))
        self.vosk.Model.side_effect = Exception("private model details")
        self.assertIsNone(load_controls(self.model, "uk", self.messages.append))
        self.assertEqual(len(self.messages), 2)
        self.assertNotIn("private", str(self.messages))
        self.assertNotIn(str(self.model), str(self.messages))

    def test_fresh_open_vocabulary_for_each_turn_including_unclear_replies(self):
        recognize = load_controls(self.model, "uk", self.messages.append)
        clips = {b"wake": "робот", b"unclear": "не знаю", b"noise": ""}
        for pcm, text in clips.items():
            decoder = Mock()
            decoder.FinalResult.return_value = json.dumps({"text": text})
            self.vosk.KaldiRecognizer.return_value = decoder
            self.assertEqual(recognize(pcm), text)
            decoder.AcceptWaveform.assert_called_once_with(pcm)
            self.vosk.KaldiRecognizer.assert_called_with(
                self.vosk.Model.return_value, SAMPLE_RATE
            )
        self.vosk.Model.assert_called_once_with(str(self.model))
        self.assertEqual(self.messages, [])

    def test_decoder_failure_or_invalid_result_exposes_no_speech(self):
        recognize = load_controls(self.model, "uk", self.messages.append)
        decoder = self.vosk.KaldiRecognizer.return_value
        decoder.FinalResult.side_effect = [Exception("private"), "private", "{}"]
        for _ in range(3):
            with self.assertRaises(TranscriptionError) as error:
                recognize(b"private")
            self.assertNotIn("private", str(error.exception))
        self.assertEqual(self.messages, [])
