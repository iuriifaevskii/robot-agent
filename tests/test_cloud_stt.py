"""Exercise requests at the HTTPS boundary, without any network or real keys."""

import io
import sqlite3
import unittest
import wave
from contextlib import closing
from datetime import date
from email.parser import BytesParser
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from robot_agent.cloud_stt import cloud_stt
from robot_agent.voice import MAX_RECORD_SECONDS, SAMPLE_RATE, VoiceError

_PCM = b"\x01\x02" * SAMPLE_RATE


def allowed():
    return True


class CloudSpeechTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.database = Path(directory) / "robot.sqlite3"
        self.https = self.enterContext(patch("robot_agent.cloud_stt.HTTPSConnection"))
        self.connection = self.https.return_value
        self.response = self.connection.getresponse.return_value
        self.response.status = 200
        self.response.read.return_value = b'{"text":"  private  words  "}'
        self.env = {
            "AGENT_STT_PROVIDER": "openai",
            "OPENAI_API_KEY": "test-openai",
            "ELEVENLABS_API_KEY": "test-elevenlabs",
        }

    def client(self, **settings):
        return cloud_stt(self.env | settings, self.database)

    def test_local_default_and_missing_credentials_never_connect(self):
        self.assertIsNone(cloud_stt({}, self.database))
        self.assertIsNone(cloud_stt({"OPENAI_API_KEY": "test-key"}, self.database))
        self.assertIsNone(self.client(AGENT_STT_PROVIDER="local"))
        for client in (
            self.client(OPENAI_API_KEY=""),
            self.client(AGENT_STT_PROVIDER="elevenlabs", ELEVENLABS_API_KEY=""),
            self.client(AGENT_STT_DAILY_SECONDS="0"),
        ):
            self.assertFalse(client.available)
            self.assertFalse(client.transcribe(_PCM, allowed).text)
        self.https.assert_not_called()
        self.assertFalse(self.database.exists())

    def test_invalid_configuration_cannot_enable_an_unexpected_route(self):
        for name, value in (
            ("AGENT_STT_PROVIDER", "other"),
            ("AGENT_STT_FALLBACK", "elevenlabs"),
            ("AGENT_STT_MODEL", "scribe_v3"),
            ("AGENT_STT_LANGUAGE", "unsafe\nvalue"),
            ("AGENT_STT_TIMEOUT_SECONDS", "16"),
            ("AGENT_STT_DAILY_SECONDS", "-1"),
            ("AGENT_STT_DAILY_SECONDS", "invalid"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(VoiceError, name):
                self.client(**{name: value})

    def _form(self, host, path, auth):
        self.https.assert_called_once_with(host, timeout=5)
        self.connection.request.assert_called_once()
        method, target, body, headers = self.connection.request.call_args.args
        self.assertEqual((method, target), ("POST", path))
        self.assertEqual(headers[auth[0]], auth[1])
        content = f"Content-Type: {headers['Content-Type']}\r\n\r\n".encode()
        parts = BytesParser().parsebytes(content + body).get_payload()
        form = {
            part.get_param("name", header="Content-Disposition"): part.get_payload(
                decode=True
            )
            for part in parts
        }
        self.assertEqual(len(form), len(parts))
        with wave.open(io.BytesIO(form.pop("file"))) as audio:
            self.assertEqual(audio.getframerate(), SAMPLE_RATE)
            self.assertEqual(audio.getnchannels(), 1)
            self.assertEqual(audio.getsampwidth(), 2)
            self.assertEqual(audio.readframes(audio.getnframes()), _PCM)
        return form

    def test_openai_one_wav_and_sanitized_usage(self):
        client = self.client()
        result = client.transcribe(_PCM, allowed)
        self.assertEqual(result.text, "private words")
        self.assertNotIn(result.text, repr(result))
        self.assertNotIn("test-openai", repr(client))
        self.assertIn("1.000 s", result.diagnostic)
        self.assertIn("$0.000075", result.diagnostic)
        form = self._form(
            "api.openai.com",
            "/v1/audio/transcriptions",
            ("Authorization", "Bearer test-openai"),
        )
        self.assertEqual(form, {"model": b"gpt-transcribe", "languages[]": b"uk"})

    def test_scribe_one_wav_with_an_independent_key_and_language(self):
        client = self.client(AGENT_STT_PROVIDER="elevenlabs", AGENT_STT_LANGUAGE="en")
        result = client.transcribe(_PCM, allowed)
        self.assertEqual(result.text, "private words")
        self.assertIn("$0.000056", result.diagnostic)
        form = self._form(
            "api.elevenlabs.io",
            "/v1/speech-to-text",
            ("xi-api-key", "test-elevenlabs"),
        )
        self.assertEqual(
            form,
            {
                "model_id": b"scribe_v3",
                "language_code": b"en",
                "tag_audio_events": b"false",
            },
        )

    def test_offline_timeout_or_provider_error_never_retries_or_leaks(self):
        for status, reply in (
            (200, OSError("private")),
            (200, TimeoutError("private")),
            (200, b"private"),
            (200, b"x" * 70000),
            (302, b"private"),
            (429, b"private"),
            (500, b"private"),
        ):
            with self.subTest(status=status, reply=type(reply)):
                self.connection.reset_mock()
                self.response.status = status
                self.response.read.side_effect = [reply]
                result = self.client().transcribe(_PCM, allowed)
                self.assertFalse(result.text)
                self.assertTrue(result.fallback)
                self.assertIn("local", result.diagnostic)
                self.assertNotIn("private", result.diagnostic)
                self.connection.request.assert_called_once()

    def test_empty_success_is_not_an_invitation_to_guess(self):
        for reply in (b'{"text":""}', b'{"text":"..."}'):
            self.response.read.return_value = reply
            result = self.client().transcribe(_PCM, allowed)
            self.assertFalse(result.text)
            self.assertFalse(result.fallback)
            self.assertIn("no speech", result.diagnostic)

    def test_stale_or_unbounded_clips_never_upload(self):
        client = self.client()
        for pcm in (b"", b"1", _PCM * (MAX_RECORD_SECONDS + 1)):
            self.assertFalse(client.transcribe(pcm, allowed).text)
        self.assertFalse(client.transcribe(_PCM, lambda: False).text)
        self.https.assert_not_called()
        permission = Event()
        permission.set()
        self.connection.connect.side_effect = permission.clear
        result = client.transcribe(_PCM, permission.is_set)
        self.assertFalse(result.text)
        self.connection.request.assert_not_called()

    def test_stale_success_is_ignored(self):
        permission = Event()
        permission.set()
        self.connection.request.side_effect = lambda *_: permission.clear()
        result = self.client().transcribe(_PCM, permission.is_set)
        self.assertFalse(result.text)
        self.connection.request.assert_called_once()

    def test_response_after_the_deadline_is_not_used(self):
        def late_reply(_limit):
            clock.return_value = 6
            return b'{"text":"too late"}'

        self.response.read.side_effect = late_reply
        with patch("robot_agent.cloud_stt.time.monotonic", return_value=0) as clock:
            result = self.client().transcribe(_PCM, allowed)
        self.assertFalse(result.text)
        self.assertIn("timeout", result.diagnostic)
        self.connection.request.assert_called_once()

    def test_budget_survives_timeout_restart_and_provider_switch(self):
        self.env["AGENT_STT_DAILY_SECONDS"] = "1"
        self.response.read.side_effect = [TimeoutError(), b'{"text":"hello"}']
        half = _PCM[:SAMPLE_RATE]
        self.assertFalse(self.client().transcribe(half, allowed).text)
        other = self.client(AGENT_STT_PROVIDER="elevenlabs")
        self.assertEqual(other.transcribe(half, allowed).text, "hello")
        result = self.client().transcribe(half, allowed)
        self.assertFalse(result.text)
        self.assertIn("daily budget", result.diagnostic)
        self.assertEqual(self.connection.request.call_count, 2)
        with patch("robot_agent.cloud_stt.date") as calendar:
            calendar.today.return_value = date(2050, 1, 1)
            self.response.read.side_effect = None
            self.assertTrue(self.client().transcribe(_PCM, allowed).text)

    def test_unavailable_budget_refuses_upload(self):
        with closing(sqlite3.connect(self.database)) as busy:
            busy.execute("BEGIN IMMEDIATE")
            result = self.client().transcribe(_PCM, allowed)
        self.assertFalse(result.text)
        self.assertIn("budget unavailable", result.diagnostic)
        self.https.assert_not_called()
