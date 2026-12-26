"""Exercise Ukrainian Piper, Silero and whisper.cpp without physical devices."""

import argparse
import subprocess
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

from robot_agent import onboarding
from robot_agent.voice import SAMPLE_RATE, LocalVoice

PHRASE = "Привіт, мене звати Олена. Я живу в Україні."
AGREEMENTS = (
    "Так.",
    "Так, погоджуюся.",
    "Підтверджую.",
    "Так, я згоден.",
    "Так, я згодна.",
)
REFUSALS = ("ні.", "Скасуй реєстрацію.", "Стоп, стоп, стоп.")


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
    from robot_agent.detection import (
        DEFAULT_VAD,
        FRAME,
        Detection,
        Segmenter,
        Silero,
        pcm_samples,
    )

    score = Silero(DEFAULT_VAD)
    clips = []
    config = Detection()
    segmenter = Segmenter(config, short=short_reply)
    with wave.open(str(speech), "rb") as wav:
        pcm = wav.readframes(wav.getnframes())
    # A short lead-in for pre-roll and one second to finish the clip.
    pcm = bytes(SAMPLE_RATE // 2) + pcm + bytes(2 * SAMPLE_RATE)
    size = 2 * FRAME
    for offset in range(0, len(pcm) - size + 1, size):
        audio = pcm_samples(pcm[offset : offset + size])
        clip = segmenter.feed(audio, offset / (2 * SAMPLE_RATE), score(audio))
        if clip:
            clips.append(clip)
            segmenter = Segmenter(config)
    return clips


def _check_replies(voice: LocalVoice, directory: Path) -> None:
    """Report synthetic misses without treating a Piper voice as a human benchmark."""
    correct = 0
    for phrase in (*AGREEMENTS, *REFUSALS):
        with TemporaryDirectory(dir=directory) as tmp:
            clips = _detect(_synthesize(voice, Path(tmp), phrase), short_reply=True)
        text = ""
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
        # Only the generated fixtures enter this diagnostic. No microphone input.
        print(f"Synthetic reply «{phrase}» -> {text!r} -> {result}")
        if phrase in REFUSALS and result == "confirmed":
            raise SystemExit("A synthetic refusal was mistaken for consent.")
        expected = "confirmed" if phrase in AGREEMENTS else "declined"
        correct += result == expected
    total = len(AGREEMENTS) + len(REFUSALS)
    print(f"Synthetic replies classified correctly: {correct}/{total}.")
    if correct < total:
        print("Some replies were missed. Check the individual results above.")


def _check_wake(voice: LocalVoice, directory: Path) -> None:
    from robot_agent.voice_loop import (
        DEFAULT_WAKE,
        local_only,
        wake_prompt,
        wake_request,
    )

    prompt = wake_prompt(DEFAULT_WAKE)
    for phrase in ("Робот, привіт.", "Робот, тільки локально."):
        with TemporaryDirectory(dir=directory) as tmp:
            clips = _detect(_synthesize(voice, Path(tmp), phrase))
        text = voice.transcribe_pcm(clips[0], prompt) if clips else ""
        awake = wake_request(text, DEFAULT_WAKE) is not None
        private = awake and local_only(text, DEFAULT_WAKE)
        print(f"Synthetic wake «{phrase}» -> {text!r} (wake={awake}, local={private})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duplex", action="store_true")
    args = parser.parse_args()
    voice = LocalVoice()
    with TemporaryDirectory(prefix="robot-agent-smoke-") as tmp:
        directory = Path(tmp)
        voice.check()
        speech = _synthesize(voice, directory, PHRASE)
        if args.duplex and not _detect(speech):
            raise SystemExit("Silero did not segment the Ukrainian Piper phrase.")
        text = voice.transcribe(speech, directory / "recognized")
        if args.duplex:
            _check_wake(voice, directory)
            _check_replies(voice, directory)
    print(text)
    keywords = ("привіт", "олена", "україн")
    if sum(word in text.casefold() for word in keywords) < 2:
        raise SystemExit("The Ukrainian transcript did not match the test phrase.")


if __name__ == "__main__":
    main()
