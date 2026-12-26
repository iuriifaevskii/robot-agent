"""Local, half-duplex audio for the voice CLI. No model credentials are needed."""

import json
import re
import shutil
import subprocess
import sys
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from robot_agent.eyes import Eye, ShowEyes, ignore_eyes
from robot_agent.interrupt import Interrupted

DEFAULT_WHISPER_MODEL = Path(".voice-models/ggml-base.bin")
DEFAULT_PIPER_MODEL = Path(".voice-models/uk_UA-ukrainian_tts-medium.onnx")
SAMPLE_RATE = 16_000
MAX_RECORD_SECONDS = 15
UKRAINIAN_DIGITS = (
    "нуль",
    "один",
    "два",
    "три",
    "чотири",
    "п'ять",
    "шість",
    "сім",
    "вісім",
    "дев'ять",
)


class VoiceError(Exception):
    """A recoverable audio setup, recording, transcription or playback error."""


class TranscriptionError(VoiceError):
    """Speech was captured but not transcribed. The person can repeat it."""


class SpeechTooLong(VoiceError):
    """Speech reached the capture limit and was discarded whole."""


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


def play_wav(audio: Path) -> None:
    _run("Playback (check the output device)", ["play", "-q", str(audio)])


@dataclass(frozen=True)
class LocalVoice:
    whisper_model: Path = DEFAULT_WHISPER_MODEL
    piper_model: Path = DEFAULT_PIPER_MODEL
    language: str = "uk"
    playback: Callable[[Path], None] = play_wav
    eyes: ShowEyes = ignore_eyes

    def check(self) -> None:
        for program in ("rec", "whisper-cli", "play"):
            if shutil.which(program) is None:
                raise VoiceError(f"Voice setup: {program} is missing from PATH.")
        if find_spec("piper_tts") is None:
            raise VoiceError(
                "Voice setup: install requirements-voice.txt in this venv."
            )
        for path in (
            self.whisper_model,
            self.piper_model,
            Path(f"{self.piper_model}.json"),
        ):
            if not path.is_file():
                raise VoiceError(f"Voice setup: missing model file {path}.")
        if self.language != "en" and re.search(r"\.en[.-]", self.whisper_model.name):
            raise VoiceError("Voice setup: use a multilingual Whisper model.")

    def listen(self) -> str:
        """Close capture before running STT. Delete the WAV and text on all exits."""
        with TemporaryDirectory(prefix="robot-agent-listen-") as tmp:
            audio = Path(tmp) / "speech.wav"
            self.eyes(Eye.LISTENING)
            _run(
                "Recording (check microphone access and input device)",
                [
                    "rec",
                    "-q",
                    "-c",
                    "1",
                    "-r",
                    str(SAMPLE_RATE),
                    "-b",
                    "16",
                    "-e",
                    "signed-integer",
                    str(audio),
                    "trim",
                    "0",
                    str(MAX_RECORD_SECONDS),
                    "silence",
                    "1",
                    "0.1",
                    "1%",
                    "1",
                    "1.2",
                    "1%",
                ],
                timeout=MAX_RECORD_SECONDS + 8,
            )
            try:
                with wave.open(str(audio), "rb") as wav:
                    if wav.getnframes() < SAMPLE_RATE // 10:
                        return ""
            except (OSError, EOFError, wave.Error) as exc:
                raise VoiceError("Recording produced an unreadable WAV.") from exc
            self.eyes(Eye.PROCESSING)
            return self.transcribe(audio, Path(tmp) / "transcript")

    def transcribe(self, audio: Path, output: Path, prompt: str = "") -> str:
        args = [
            "whisper-cli",
            "-m",
            str(self.whisper_model),
            "-l",
            self.language,
            "-f",
            str(audio),
            "-nt",
            "-otxt",
            "-of",
            str(output),
            *(["--prompt", prompt] if prompt else []),
        ]
        try:
            _run("Whisper transcription (check the model and language)", args)
        except VoiceError as exc:
            raise TranscriptionError(str(exc)) from exc
        try:
            text = Path(f"{output}.txt").read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise TranscriptionError(
                "Whisper did not produce a readable transcript."
            ) from exc
        # Whisper may emit standalone noise markers such as [BLANK_AUDIO].
        lines = (
            line.strip()
            for line in text.splitlines()
            if not re.fullmatch(r"(?:\s*(?:\[[^\]]*\]|\([^()]*\)))+[\s.!?]*", line)
        )
        text = " ".join(" ".join(lines).split())
        # Whisper can return the supplied recognition hint verbatim on noise.
        # Reject only a complete hint, preserving wake plus an actual request.
        if prompt and _words(text) == _words(prompt):
            return ""
        return text if any(char.isalnum() for char in text) else ""

    def transcribe_pcm(self, pcm: bytes, prompt: str = "") -> str:
        with TemporaryDirectory(prefix="robot-agent-listen-") as tmp:
            audio = Path(tmp) / "speech.wav"
            with wave.open(str(audio), "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            return self.transcribe(audio, Path(tmp) / "transcript", prompt)

    def synthesize(
        self, text: str, output: Path, cancelled: Callable[[], bool] | None = None
    ) -> None:
        stage = "Piper synthesis (check the voice model and its JSON configuration)"
        args = [
            sys.executable,
            "-m",
            "piper_tts",
            "-m",
            str(self.piper_model),
            "-f",
            str(output),
        ]
        prepared = _synthesis_text(text, self.piper_model)
        if cancelled is None:
            _run(stage, args, text=prepared)
        else:
            run_interruptible(stage, args, cancelled, text=prepared)
        try:
            with wave.open(str(output), "rb") as wav:
                if wav.getnframes() == 0:
                    raise VoiceError("Piper produced an empty WAV.")
        except (OSError, EOFError, wave.Error) as exc:
            raise VoiceError("Piper did not produce a readable WAV.") from exc

    def speak(self, text: str) -> None:
        with TemporaryDirectory(prefix="robot-agent-speak-") as tmp:
            audio = Path(tmp) / "reply.wav"
            self.eyes(Eye.PROCESSING)
            self.synthesize(text, audio)
            try:
                self.playback(audio)
            finally:
                self.eyes(Eye.IDLE)


def _synthesis_text(text: str, model: Path) -> str:
    """Adapt unsupported uppercase letters for Piper's case-sensitive text voices."""
    try:
        config = json.loads(Path(f"{model}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VoiceError("Piper could not read the voice configuration.") from exc
    if not isinstance(config, dict):
        raise VoiceError("Piper voice configuration must be a JSON object.")
    if config.get("phoneme_type") != "text":
        return text
    symbols = config.get("phoneme_id_map", {})
    if not isinstance(symbols, dict):
        raise VoiceError("Piper voice configuration has an invalid alphabet.")
    language = config.get("language")
    if (
        isinstance(language, dict)
        and language.get("family") == "uk"
        and set("0123456789").isdisjoint(symbols)
    ):
        text = re.sub(r"[0-9]+", _speak_digits, text)
    # Ukrainian grapheme voices omit capital letters. Piper drops unknown
    # codepoints, e.g. the initial consonant in a greeting or proper name.
    forms = {}
    for char in set(text).difference(symbols):
        candidate = "'" if char in ("\u2019", "\u02bc") else char.lower()
        if candidate in symbols:
            forms[ord(char)] = candidate
    return text.translate(forms)


def _speak_digits(match: re.Match[str]) -> str:
    return " ".join(UKRAINIAN_DIGITS[int(digit)] for digit in match[0])


def _run(stage: str, args: list[str], *, text: str = "", timeout: int = 120) -> None:
    try:
        subprocess.run(
            args,
            input=text.encode("utf-8"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise VoiceError(f"{stage} timed out.") from exc
    except (OSError, subprocess.CalledProcessError) as exc:
        raise VoiceError(f"{stage} failed.") from exc


def run_interruptible(
    stage: str, args: list[str], cancelled: Callable[[], bool], *, text: str = ""
) -> None:
    """Reap the child before its temporary directory can be reused or removed."""
    if cancelled():
        raise Interrupted
    try:
        with subprocess.Popen(
            args,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ) as process:
            try:
                _communicate(process, text.encode(), cancelled)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()
            if process.returncode:
                raise VoiceError(f"{stage} failed.")
    except (OSError, subprocess.SubprocessError) as exc:
        raise VoiceError(f"{stage} failed or timed out.") from exc


def _communicate(process, data, cancelled):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if cancelled():
            raise Interrupted
        try:
            process.communicate(input=data, timeout=0.025)
            return
        except subprocess.TimeoutExpired:
            data = None
    raise subprocess.TimeoutExpired(process.args, 120)
