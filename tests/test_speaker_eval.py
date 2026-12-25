from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from unittest import TestCase
from unittest.mock import Mock, patch

from eval import speaker_eval as bench
from robot_agent import speaker
from robot_agent.camera import PreviewError


class SpeakerEvaluationTests(TestCase):
    def setUp(self):
        self.audio = self.enterContext(patch.object(bench, "microphone"))
        self.model = self.enterContext(patch.object(speaker, "SpeakerModel"))
        self.log = self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))

    def test_live_input_requires_separate_consent(self):
        with self.assertRaises(SystemExit):
            bench.main([])
        self.model.assert_not_called()
        self.audio.assert_not_called()
        self.assertFalse(self.log.getvalue())

    def test_no_metrics_for_failed_capture_or_model(self):
        capture = Mock()
        capture.next_clip.return_value = None
        self.audio.return_value = nullcontext(capture)
        with self.assertRaises(SystemExit):
            bench.main(["--consent"])
        self.model.side_effect = PreviewError("private model details")
        with self.assertRaises(SystemExit):
            bench.main(["--synthetic"])
        self.assertFalse(self.log.getvalue())
        self.assertNotIn("private", self.errors.getvalue())

    def test_live_rates_separate_overlap_replay_and_short_utterances(self):
        capture = Mock()
        capture.next_clip.return_value = b"private speech", False
        self.audio.return_value = nullcontext(capture)
        self.model.return_value.sample.side_effect = [
            "private vector",
            "private vector",
            "private vector",
            "match",
            "different",
            speaker.UnclearSpeech("private"),
            speaker.UnclearSpeech("private"),
            "match",
            speaker.UnclearSpeech("private"),
            "match",
            "different",
            "different",
            "different",
        ]
        with (
            patch.object(speaker, "reference", return_value="private") as enroll,
            patch.object(speaker, "matches", side_effect=lambda _, v: v == "match"),
        ):
            bench.main(["--consent", "--rounds", "2"])
        enroll.assert_called_once_with(["private vector"] * 3)
        self.assertEqual(capture.discard.call_count, 13)
        self.assertNotIn("private", self.log.getvalue() + self.errors.getvalue())
        report = self.report()
        self.assertEqual(report["checks"], 10)
        self.assertEqual(report["far"], 0.5)
        self.assertEqual(report["frr"], 0.5)
        self.assertEqual(report["accepted"]["playback"], 1)
        self.assertEqual(report["accepted"]["short"], 0)
        self.assertEqual(report["accepted"]["overlap"], 0)
        self.assertGreaterEqual(report["median_wall_ms"], 0)
        self.assertGreaterEqual(report["median_process_cpu_ms"], 0)
        self.assertGreater(report["peak_process_rss_mib"], 0)

    def test_synthetic_smoke_uses_models_without_devices(self):
        self.model.return_value.sample.side_effect = lambda data: data
        with (
            patch.object(bench, "_render", side_effect=[b"AA", b"AA", b"BB", b"A"]),
            patch.object(speaker, "matches", side_effect=lambda a, b: a == b),
        ):
            bench.main(["--synthetic"])
        self.audio.assert_not_called()
        self.assertEqual(self.model.return_value.sample.call_count, 6)
        self.assertIn("synthetic", self.report()["mode"])
        self.assertEqual(self.report()["accepted"]["playback"], 1)

    def report(self):
        import json

        return json.loads(self.log.getvalue())
