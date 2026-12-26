"""One eligible utterance per request. Never retry an audio upload."""

import io
import json
import re
import secrets
import sqlite3
import time
import wave
from collections.abc import Callable, Mapping
from contextlib import closing
from dataclasses import dataclass, field
from datetime import date
from http.client import HTTPException, HTTPSConnection
from pathlib import Path

from robot_agent.voice import MAX_RECORD_SECONDS, SAMPLE_RATE, VoiceError

_MODELS = {"openai": "gpt-transcribe", "elevenlabs": "scribe_v3"}
_USD_PER_SECOND = {"openai": 0.0045 / 60, "elevenlabs": 0.20 / 3600}
_MAX_RESPONSE = 64 * 1024
_BYTES_PER_SECOND = 2 * SAMPLE_RATE


@dataclass(frozen=True)
class Result:
    text: str = field(repr=False)
    diagnostic: str
    estimated_usd: float = 0.0
    fallback: bool = False


class _Unavailable(Exception):
    """A fixed reason safe to report to the operator."""


@dataclass(frozen=True)
class CloudSTT:
    provider: str
    model: str
    language: str
    key: str = field(repr=False)
    database: Path
    daily_seconds: int
    timeout: int

    @property
    def available(self) -> bool:
        return bool(self.key) and self.daily_seconds > 0

    def transcribe(self, pcm: bytes, allowed: Callable[[], bool]) -> Result:
        """The caller owns the turn deadline and cancellation, including DNS."""
        started = time.monotonic()
        if not allowed():
            return Result("", "STT cancelled")
        try:
            self._reserve(pcm)
        except sqlite3.Error:
            return Result(
                "", "STT budget unavailable, using local recognition", fallback=True
            )
        except _Unavailable as exc:
            return Result("", f"STT {exc}, using local recognition", fallback=True)

        seconds = len(pcm) / _BYTES_PER_SECOND
        cost = _USD_PER_SECOND[self.provider] * seconds
        text, outcome = self._attempt(pcm, allowed, started)
        elapsed = round((time.monotonic() - started) * 1000)
        return Result(
            text or "",
            f"STT {self.provider} {outcome}, {elapsed} ms, "
            f"{seconds:.3f} s reserved, estimated ${cost:.6f}",
            cost,
            fallback=text is None,
        )

    def _reserve(self, pcm: bytes) -> None:
        if not self.key:
            raise _Unavailable("missing credentials")
        if not self.daily_seconds:
            raise _Unavailable("zero daily budget")
        if len(pcm) % 2 or not 0 < len(pcm) <= MAX_RECORD_SECONDS * _BYTES_PER_SECOND:
            raise _Unavailable("invalid audio length")

        # Count attempted seconds even on timeout. The server may have billed them.
        with closing(sqlite3.connect(self.database, timeout=0.2)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                """CREATE TABLE IF NOT EXISTS stt_usage (
                    day TEXT NOT NULL, provider TEXT NOT NULL,
                    samples INTEGER NOT NULL, attempts INTEGER NOT NULL,
                    PRIMARY KEY (day, provider))"""
            )
            today = date.today().isoformat()
            used = db.execute(
                "SELECT COALESCE(SUM(samples), 0) FROM stt_usage WHERE day = ?",
                (today,),
            ).fetchone()[0]
            samples = len(pcm) // 2
            if used + samples > self.daily_seconds * SAMPLE_RATE:
                raise _Unavailable("daily budget exhausted")
            db.execute(
                """INSERT INTO stt_usage (day, provider, samples, attempts)
                   VALUES (?, ?, ?, 1) ON CONFLICT(day, provider) DO UPDATE SET
                   samples = samples + excluded.samples, attempts = attempts + 1""",
                (today, self.provider, samples),
            )

    def _attempt(
        self, pcm: bytes, allowed: Callable[[], bool], started: float
    ) -> tuple[str | None, str]:
        """None permits local fallback. An empty string is a final empty result."""

        def check() -> None:
            if not allowed():
                raise _Unavailable("cancelled")
            if time.monotonic() - started >= self.timeout:
                raise TimeoutError

        try:
            transcript = self._post(pcm, check)
            check()
            return transcript, "recognized" if transcript else "no speech"
        except _Unavailable as exc:
            if str(exc) == "cancelled":
                return "", "cancelled"
            reason = str(exc)
        except TimeoutError:
            reason = "timeout"
        except (OSError, HTTPException):
            reason = "connection failure"
        except (ValueError, RecursionError):
            reason = "invalid response"
        return None, f"{reason}, using local recognition"

    def _post(self, pcm: bytes, check: Callable[[], None]) -> str:
        if self.provider == "openai":
            host, path = "api.openai.com", "/v1/audio/transcriptions"
            headers = {"Authorization": f"Bearer {self.key}"}
            fields = {"model": self.model, "languages[]": self.language}
        else:
            host, path = "api.elevenlabs.io", "/v1/speech-to-text"
            headers = {"xi-api-key": self.key}
            fields = {
                "model_id": self.model,
                "language_code": self.language,
                "tag_audio_events": "false",
            }
        boundary = secrets.token_hex(16)
        headers["Content-Type"] = f"multipart/form-data; boundary={boundary}"
        body = _multipart(boundary, fields, pcm)
        check()
        with closing(HTTPSConnection(host, timeout=self.timeout)) as connection:
            connection.connect()
            check()  # The person may have left during DNS or the TLS handshake.
            connection.request("POST", path, body, headers)
            response = connection.getresponse()
            if response.status != 200:
                raise _Unavailable(f"HTTP {response.status}")
            raw = response.read(_MAX_RESPONSE + 1)
        if len(raw) > _MAX_RESPONSE:
            raise _Unavailable("oversized response")
        payload = json.loads(raw)
        text = payload.get("text") if isinstance(payload, dict) else None
        if not isinstance(text, str):
            raise _Unavailable("no transcript")
        if not any(c.isalnum() for c in text):
            return ""
        text = " ".join(text.split())
        if not text.isprintable() or len(text) > 2048:
            raise _Unavailable("invalid transcript")
        return text


def _multipart(boundary: str, fields: dict[str, str], pcm: bytes) -> bytes:
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm)
    part = f"--{boundary}\r\nContent-Disposition: form-data; name="
    form = "".join(
        f'{part}"{name}"\r\n\r\n{value}\r\n' for name, value in fields.items() if value
    )
    return b"".join(
        (
            f'{form}{part}"file"; filename="speech.wav"\r\n'.encode(),
            b"Content-Type: audio/wav\r\n\r\n",
            audio.getvalue(),
            f"\r\n--{boundary}--\r\n".encode(),
        )
    )


def _limit(env: Mapping[str, str], name: str, default: int, bounds: range) -> int:
    try:
        value = int(env.get(name, str(default)))
    except ValueError:
        value = -1
    if value not in bounds:
        raise VoiceError(f"{name} must be from {bounds.start} to {bounds.stop - 1}.")
    return value


def cloud_stt(env: Mapping[str, str], database: Path) -> CloudSTT | None:
    """Only an explicit provider setting enables the optional network client."""
    provider = env.get("AGENT_STT_PROVIDER", "").strip().lower()
    if provider in ("", "local"):
        return None
    if provider not in _MODELS:
        raise VoiceError("Choose local, openai or elevenlabs for AGENT_STT_PROVIDER.")
    model = env.get("AGENT_STT_MODEL", "").strip() or _MODELS[provider]
    if model != _MODELS[provider]:
        raise VoiceError(f"Use AGENT_STT_MODEL={_MODELS[provider]} for {provider}.")
    if env.get("AGENT_STT_FALLBACK", "local").strip() != "local":
        raise VoiceError("Only AGENT_STT_FALLBACK=local is supported.")
    language = env.get("AGENT_STT_LANGUAGE", "").strip().lower() or "uk"
    if language != "auto" and not re.fullmatch("[a-z]{2}", language):
        raise VoiceError("Use a two-letter language or auto for AGENT_STT_LANGUAGE.")
    key = env.get(f"{provider.upper()}_API_KEY", "").strip()
    return CloudSTT(
        provider,
        model,
        "" if language == "auto" else language,
        key if re.fullmatch(r"[!-~]+", key) else "",
        database,
        _limit(env, "AGENT_STT_DAILY_SECONDS", 1800, range(86401)),
        _limit(env, "AGENT_STT_TIMEOUT_SECONDS", 5, range(1, 16)),
    )
