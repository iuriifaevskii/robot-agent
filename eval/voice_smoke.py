"""File-only Ukrainian Piper → whisper.cpp smoke test. Run as python -m eval.voice_smoke."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from robot_agent.voice import LocalVoice

PHRASE = "Привіт, мене звати Олена. Я живу в Україні."


def main() -> None:
    voice = LocalVoice()
    voice.check()
    with TemporaryDirectory(prefix="robot-agent-smoke-") as tmp:
        directory = Path(tmp)
        source = directory / "piper.wav"
        speech = directory / "speech.wav"
        voice.synthesize(PHRASE, source)
        subprocess.run(
            ["sox", str(source), "-r", "16000", "-c", "1", "-b", "16", str(speech)],
            check=True,
        )
        text = voice.transcribe(speech, directory / "recognized")
    print(text)
    if not any(word in text.casefold() for word in ("привіт", "олена", "україн")):
        raise SystemExit("The Ukrainian transcript did not match the test phrase.")


if __name__ == "__main__":
    main()
