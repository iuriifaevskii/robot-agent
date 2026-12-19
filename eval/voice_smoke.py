"""Exercise Ukrainian Piper and whisper.cpp together without physical devices."""

import argparse
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from robot_agent.voice import LocalVoice

PHRASE = "Привіт, мене звати Олена. Я живу в Україні."


def _check_detection(speech: Path) -> None:
    """Exercise the installed model on actual Piper samples without opening a mic."""
    from robot_agent.detection import DEFAULT_VAD, FRAME, Detection, Silero
    from robot_agent.duplex import Capture

    capture = Capture(Detection(), Silero(DEFAULT_VAD))
    with wave.open(str(speech), "rb") as wav:
        pcm = wav.readframes(wav.getnframes())
    # Include a full second of room silence for the model's speech tail.
    pcm += bytes(32000)
    size = 2 * FRAME
    for offset in range(0, len(pcm) - size + 1, size):
        capture.process(offset / 32000, pcm[offset : offset + size])
    if capture.clips.empty():
        raise SystemExit("Silero did not segment the Ukrainian Piper phrase.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duplex", action="store_true")
    args = parser.parse_args()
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
        if args.duplex:
            _check_detection(speech)
        text = voice.transcribe(speech, directory / "recognized")
    print(text)
    keywords = ("привіт", "олена", "україн")
    if sum(word in text.casefold() for word in keywords) < 2:
        raise SystemExit("The Ukrainian transcript did not match the test phrase.")


if __name__ == "__main__":
    main()
