"""Exercise Ukrainian Piper, whisper.cpp or Vosk without physical devices."""

import argparse
import subprocess
import wave
from contextlib import nullcontext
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


def _detect(speech: Path, *, short_reply: bool = False, mode: str = "") -> list[bytes]:
    """Exercise the installed model on actual Piper samples without opening a mic."""
    from robot_agent.detection import DEFAULT_VAD, FRAME, Detection, Silero
    from robot_agent.duplex import Capture

    capture = Capture(Detection(), Silero(DEFAULT_VAD))
    clips = []
    if mode == "standby":
        capture.segmenter.standby = True
    elif mode == "playback":
        capture.gate.begin()
        capture.gate.audible_until = float("inf")
        capture.segmenter.on_brief = lambda _at, clip: clips.append(clip)
    with wave.open(str(speech), "rb") as wav:
        pcm = wav.readframes(wav.getnframes())
    # A short lead-in for pre-roll and one second to finish the clip.
    pcm = bytes(SAMPLE_RATE // 2) + pcm + bytes(2 * SAMPLE_RATE)
    size = 2 * FRAME
    with capture.short_reply(0) if short_reply else nullcontext():
        for offset in range(0, len(pcm) - size + 1, size):
            capture.process(offset / (2 * SAMPLE_RATE), pcm[offset : offset + size])
    while item := capture.take():
        clips.append(item[0])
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


def _control(text: str) -> str:
    from robot_agent.speech_session import _confirmed
    from robot_agent.voice_loop import (
        DEFAULT_WAKE,
        local_only,
        short_command,
        wake_request,
    )

    if _confirmed(text):
        return "yes"
    addressed = wake_request(text, DEFAULT_WAKE) is not None
    if local_only(text, DEFAULT_WAKE):
        return "wake-local" if addressed else "local"
    if addressed:
        return "wake"
    if short_command(text, "", DEFAULT_WAKE):
        return "stop"
    return "no" if onboarding.declined(text) else "unclear"


def _check_controls(voice: LocalVoice, directory: Path) -> None:
    from robot_agent.local_controls import DEFAULT_CONTROLS, load_controls

    recognize = load_controls(DEFAULT_CONTROLS, "uk", print)
    if recognize is None:
        raise SystemExit("Vosk local controls were not loaded.")
    cases = (
        ("Робот", "wake"),
        ("Робот, привіт", "wake"),
        ("Так, я згоден", "yes"),
        ("Так, я згодна", "yes"),
        ("Тільки локально", "local"),
        ("Робот, локально", "wake-local"),
        ("Робот, тільки локально", "wake-local"),
        ("Робот, вимкни хмару", "wake-local"),
        (REFUSALS[0], "no"),
        ("Стоп", "stop"),
        ("Стоп, стоп, стоп", "stop"),
    )
    _compare(voice, directory, cases, recognize)


def _compare(voice, directory, cases, recognize):
    import numpy as np

    from robot_agent.stop_word import DEFAULT_PATH, load_stop, playback_text, scores

    match = load_stop()
    if match is None:
        raise SystemExit("Missing synthetic stop references.")
    references = np.load(DEFAULT_PATH, allow_pickle=False)
    negatives = (
        "Сто",
        "Стіл",
        "Сон",
        "Сироп",
        "Робота",
        "Робити",
        "Мій робот",
        "Добрий день",
        "Стопка",
        "Світло",
        "Що?",
        "Так",
        "Хлопок",
        "Стопа",
        "Стою",
        "Суп",
        "Сотня",
        "Степ",
        "Столик",
        "Дякую",
        "Старт",
        "Стік",
        "Стукіт",
        "Стук",
        "Струм",
        "Досі",
        "Стеля",
        "Стіна",
        "Сток",
        "Час",
        "Дощ",
        "Вітер",
        "Голос",
        "Хто",
        "Стовп",
    )
    cases += tuple((w, "unrelated") for w in negatives)
    cases += (("Стоп", "stop"),) * 4
    cases += (("Стоп!", "stop"), ("Стоп.", "stop")) * 2
    detected = 0
    for phrase, expected in cases:
        playback = expected in {"unrelated", "stop"}
        mode = "playback" if playback else "standby"
        with TemporaryDirectory(dir=directory) as tmp:
            speech = _synthesize(voice, Path(tmp), phrase)
            clips = _detect(speech, short_reply=expected in {"yes", "no"}, mode=mode)
        detected += len(clips)
        words = [recognize(clip) for clip in clips]
        baseline = [_control(text) for text in words]
        results = [
            _control(playback_text(text, clip, match) if playback else text)
            for text, clip in zip(words, clips, strict=True)
        ]
        if playback:
            for clip in clips:
                target, other = scores(clip, references)
                print(f"Scores {phrase} {target:.3f} vs {other:.3f}")
        print(f"Synthetic «{phrase}» expected {expected}, Vosk {baseline} -> {results}")
        if expected == "unrelated" and "stop" in results:
            print(f"False stop for synthetic «{phrase}» with local text {words}.")
        if expected in {"no", "stop", "local", "wake-local"} and "yes" in results:
            raise SystemExit("Vosk mistook a synthetic refusal for consent.")
    if not detected:
        raise SystemExit("Silero sent no synthetic control clips to Vosk.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--duplex", action="store_true")
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    voice = LocalVoice()
    with TemporaryDirectory(prefix="robot-agent-smoke-") as tmp:
        directory = Path(tmp)
        if args.controls:
            return _check_controls(voice, directory)
        voice.check()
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
