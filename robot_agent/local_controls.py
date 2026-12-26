"""Optional on-device Ukrainian recognition for private, completed voice clips."""

import json
from collections.abc import Callable
from pathlib import Path

from robot_agent.voice import SAMPLE_RATE, TranscriptionError

DEFAULT_CONTROLS = Path(".voice-models/vosk-model-small-uk-v3-small")
_UNAVAILABLE = "Vosk unavailable for local controls, using local Whisper."
_FAILED = "Local control recognition failed."


def load_controls(
    path: Path, language: str, report: Callable[[str], None]
) -> Callable[[bytes], str] | None:
    """Load one local model. Vosk's name and language lookups can download files."""
    if language.lower().replace("_", "-").split("-")[0] != "uk" or not path.is_dir():
        report(_UNAVAILABLE)
        return None
    try:
        import vosk

        vosk.SetLogLevel(-1)
        model = vosk.Model(str(path))
    except Exception:
        # Vosk raises a plain Exception if the native model cannot be loaded.
        report(_UNAVAILABLE)
        return None

    def recognize(pcm: bytes) -> str:
        if not pcm:
            return ""
        try:
            # Isolate each turn. A restricted grammar can force noise into "yes".
            recognizer = vosk.KaldiRecognizer(model, SAMPLE_RATE)
            recognizer.AcceptWaveform(pcm)
            result = json.loads(recognizer.FinalResult())
        except Exception:
            # The native binding also raises plain Exception for decoding errors.
            raise TranscriptionError(_FAILED) from None
        if not isinstance(result, dict) or not isinstance(result.get("text"), str):
            raise TranscriptionError(_FAILED)
        return result["text"].strip()

    return recognize
