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


class StopWordTests(TestCase):
    def test_only_an_isolated_playback_miss_can_be_recovered(self):
        from robot_agent.stop_word import playback_text

        match = Mock(return_value=True)
        for text in (
            "Стопа!",
            "Сироп",
            "робот",
            "не кажи стоп",
            "що це",
            "Сток",
            "Стовп",
            "Стук!",
            "Стік",
            "ток",
            "сов",
        ):
            self.assertEqual(playback_text(text, b"clip", match), text)
        match.assert_not_called()
        self.assertEqual(playback_text("", b"clip", match), "стоп")
        match.assert_called_once_with(b"clip")
        self.assertEqual(playback_text("топ", b"clip", match), "стоп")
        match.return_value = False
        self.assertEqual(playback_text("топ", b"clip", match), "топ")
        self.assertEqual(playback_text("Шум", b"clip", None), "Шум")

    def test_absent_invalid_or_truncated_references_are_optional(self):
        import numpy as np

        from robot_agent.stop_word import load_stop

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npy"
            self.assertIsNone(load_stop(path))
            path.write_bytes(b"invalid")
            self.assertIsNone(load_stop(path))
            np.save(path, np.zeros((3, 2)))
            self.assertIsNone(load_stop(path))
            path.write_bytes(path.read_bytes()[:-2])
            self.assertIsNone(load_stop(path))

    def test_second_match_and_margin_over_other_words_are_both_required(self):
        import numpy as np

        from robot_agent.stop_word import CONTRAST, POSITIVE, features, load_stop

        rng = np.random.default_rng(170)
        tone = np.sin(2 * np.pi * np.arange(3200) / 16) * 5000
        pcm = np.pad(tone, 800).astype("<i2").tobytes()
        word = features(pcm)
        refs = np.zeros((len(POSITIVE) + len(CONTRAST), *word.shape), np.float32)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npy"
            refs[0] = word
            np.save(path, refs)
            self.assertFalse(load_stop(path)(pcm))
            refs[1] = word
            np.save(path, refs)
            match = load_stop(path)
            self.assertTrue(match(pcm))
            self.assertTrue(match(np.pad(tone * 0.2, 600).astype("<i2").tobytes()))
            self.assertFalse(match(b""))
            self.assertFalse(match(bytes(SAMPLE_RATE)))
            long_clip = np.pad(tone, SAMPLE_RATE * 2).astype("<i2").tobytes()
            self.assertFalse(match(long_clip))
            noise = rng.normal(size=4800) * 3000
            self.assertFalse(match(noise.astype("<i2").tobytes()))
            refs[-1] = word
            np.save(path, refs)
            self.assertFalse(load_stop(path)(pcm))

    def test_setup_retries_only_invalid_synthetic_words_and_has_a_bound(self):
        import numpy as np

        from scripts import setup_stop

        voice = Mock()
        tone = np.sin(2 * np.pi * np.arange(3200) / 16) * 5000
        pcm = tone.astype("<i2").tobytes()
        with patch.object(setup_stop.subprocess, "check_output") as convert:
            convert.side_effect = [b"", pcm, pcm]
            for phrase in ("Стоп", "Стопа"):
                self.assertIsNotNone(setup_stop._example(voice, "file.wav", phrase))
            words = [call.args[0] for call in voice.synthesize.call_args_list]
            self.assertEqual(words, ["Стоп", "Стоп", "Стопа"])
            convert.side_effect = None
            convert.return_value = b""
            voice.reset_mock()
            with self.assertRaisesRegex(SystemExit, "three attempts"):
                setup_stop._example(voice, "file.wav", "Стоп")
            self.assertEqual(voice.synthesize.call_count, 3)
