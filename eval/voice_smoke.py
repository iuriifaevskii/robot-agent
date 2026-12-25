"""Exercise Ukrainian Piper and whisper.cpp together without physical devices."""

import argparse
import subprocess
import wave
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

from robot_agent import onboarding
from robot_agent.voice import SAMPLE_RATE, LocalVoice

PHRASE = "Привіт, мене звати Олена. Я живу в Україні."
REFUSALS = ("ні.", "Скасуй реєстрацію.")


def _synthesize(voice: LocalVoice, directory: Path, phrase: str) -> Path:
    source = directory / "piper.wav"
    speech = directory / "speech.wav"
    voice.synthesize(phrase, source)
    subprocess.run(
        ["sox", str(source), "-r", "16000", "-c", "1", "-b", "16", str(speech)],
        check=True,
    )
    return speech


def _detect(speech: Path, *, short_reply: bool = False) -> list[bytes]:
    """Exercise the installed model on actual Piper samples without opening a mic."""
    from robot_agent.detection import DEFAULT_VAD, FRAME, Detection, Silero
    from robot_agent.duplex import Capture

    capture = Capture(Detection(), Silero(DEFAULT_VAD))
    with wave.open(str(speech), "rb") as wav:
        pcm = wav.readframes(wav.getnframes())
    # A short lead-in for pre-roll and one second to finish the clip.
    pcm = bytes(SAMPLE_RATE // 2) + pcm + bytes(2 * SAMPLE_RATE)
    size = 2 * FRAME
    with capture.short_reply(0) if short_reply else nullcontext():
        for offset in range(0, len(pcm) - size + 1, size):
            capture.process(offset / (2 * SAMPLE_RATE), pcm[offset : offset + size])
    clips = []
    while item := capture.take():
        clips.append(item[0])
    return clips


def _check_replies(voice: LocalVoice, directory: Path) -> None:
    """Report synthetic misses without treating a Piper voice as a human benchmark."""
    for phrase in ("Так.", "Так, погоджуюся.", "Підтверджую.", *REFUSALS):
        with TemporaryDirectory(dir=directory) as tmp:
            clips = _detect(_synthesize(voice, Path(tmp), phrase), short_reply=True)
        if not clips:
            result = "no speech detected"
        elif len(clips) > 1:
            result = "multiple clips"
        else:
            text = voice.transcribe_pcm(clips[0])
            if onboarding.confirms(text):
                result = "confirmed"
            elif onboarding.declined(text):
                result = "declined"
            else:
                result = "unclear words" if text else "empty transcript"
        print(f"Synthetic reply «{phrase}» -> {result}")
        if phrase in REFUSALS and result == "confirmed":
            raise SystemExit("A synthetic refusal was mistaken for consent.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duplex", action="store_true")
    args = parser.parse_args()
    voice = LocalVoice()
    voice.check()
    with TemporaryDirectory(prefix="robot-agent-smoke-") as tmp:
        directory = Path(tmp)
        speech = _synthesize(voice, directory, PHRASE)
        if args.duplex and not _detect(speech):
            raise SystemExit("Silero did not segment the Ukrainian Piper phrase.")
        text = voice.transcribe(speech, directory / "recognized")
        if args.duplex:
            _check_replies(voice, directory)
    print(text)
    keywords = ("привіт", "олена", "україн")
    if sum(word in text.casefold() for word in keywords) < 2:
        raise SystemExit("The Ukrainian transcript did not match the test phrase.")


if __name__ == "__main__":
    main()
