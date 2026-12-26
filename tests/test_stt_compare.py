import json
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from eval import stt_compare
from robot_agent.voice import SAMPLE_RATE


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))
        self.out = self.enterContext(redirect_stdout(StringIO()))
        self.err = self.enterContext(redirect_stderr(StringIO()))
        self.local = Mock()
        self.local.transcribe_pcm.return_value = "Приватна фраза!"
        self.provider = Mock()
        self.cloud = self.provider.return_value
        self.cloud.provider = "openai"
        engines = (self.local, self.provider)
        self.enterContext(patch.object(stt_compare, "_clients", return_value=engines))
        references = self.directory / "references.txt"
        references.write_text("приватна фраза\n" * 20, encoding="utf-8")
        for i in range(1, 21):
            with wave.open(str(self.directory / f"sample-{i:02d}.wav"), "wb") as out:
                out.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                out.writeframes(bytes([i, 1]) * 2000)
        (self.directory / "enrollment.wav").write_bytes(b"ignored")

    def run_benchmark(self, *args):
        stt_compare.main([str(self.directory), *args])
        log = self.out.getvalue() + self.err.getvalue()
        self.assertNotIn(str(self.directory), log)
        self.assertNotIn("фраза", log)
        return json.loads(self.out.getvalue())

    def test_local_by_default(self):
        report = self.run_benchmark()
        self.assertEqual(report["local"]["exact_matches"], 20)
        self.assertEqual(self.local.transcribe_pcm.call_count, 20)
        self.provider.assert_not_called()

    def test_same_audio_and_no_fallback_credit_for_remote(self):
        self.cloud.transcribe.side_effect = [
            SimpleNamespace(text=t, estimated_usd=0.01)
            for t in ["Приватна фраза"] * 18 + ["", "інша фраза"]
        ]
        remote = self.run_benchmark("--consented-upload", "openai")["openai"]
        self.assertEqual(remote["failed"], 1)
        self.assertEqual(remote["local_fallbacks"], 1)
        self.assertEqual(remote["exact_matches"], 18)
        self.assertEqual(remote["estimated_usd"], 0.2)
        self.assertGreaterEqual(remote["p95_ms"], remote["median_ms"])
        self.assertEqual(
            [c.args[0] for c in self.cloud.transcribe.call_args_list],
            [c.args[0] for c in self.local.transcribe_pcm.call_args_list],
        )

    def test_provider_mismatch_or_invalid_final_clip_blocks_entire_upload(self):
        with self.assertRaises(SystemExit):
            self.run_benchmark("--consented-upload", "elevenlabs")
        path = self.directory / "sample-20.wav"
        path.write_bytes(b"invalid")
        with self.assertRaises(SystemExit):
            self.run_benchmark("--consented-upload", "openai")
        path.unlink()
        path.symlink_to(self.directory / "sample-01.wav")
        with self.assertRaises(SystemExit):
            self.run_benchmark("--consented-upload", "openai")
        self.cloud.transcribe.assert_not_called()
        self.assertNotIn(str(self.directory), self.err.getvalue())

    def test_budget_denials_are_not_counted_as_fast_cloud_responses(self):
        self.cloud.transcribe.return_value = SimpleNamespace(text="", estimated_usd=0)
        remote = self.run_benchmark("--consented-upload", "openai")["openai"]
        self.assertEqual(remote["skipped"], 20)
        self.assertEqual(remote["local_fallbacks"], 20)
        self.assertIsNone(remote["p95_ms"])
