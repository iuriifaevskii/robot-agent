"""Exercise Ukrainian Piper, whisper.cpp or Vosk without physical devices."""

import argparse
import json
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
    return _compare(voice, directory, cases, recognize)


def _compare(voice, directory, cases, recognize):
    import vosk

    from robot_agent.local_controls import DEFAULT_CONTROLS

    model = vosk.Model(str(DEFAULT_CONTROLS))
    grammar = [
        "робот",
        "робот локально",
        "робот тільки локально",
        "робот вимкни хмару",
        "стоп",
        "стій",
        "стоп стоп стоп",
        "[unk]",
        "<UNK>",
    ]
    print("Graph files", [p.name for p in (DEFAULT_CONTROLS / "graph").glob("*")])
    print("Words", [(w, model.vosk_model_find_word(w)) for w in grammar])
    negatives = (
        "Сто",
        "Стіл",
        "Сон",
        "Сироп",
        "Робота",
        "Робити",
        "Мій робот",
        "Добрий день",
        "Будь ласка",
        "Стопка",
        "Світло",
        "Що?",
        "Так",
        "Ні",
        "Дякую",
    )
    cases += tuple((w, "unrelated") for w in negatives)
    detected = 0
    for phrase, expected in cases:
        with TemporaryDirectory(dir=directory) as tmp:
            speech = _synthesize(voice, Path(tmp), phrase)
            clips = _detect(speech, short_reply=expected in {"yes", "no"})
        detected += len(clips)
        for clip in clips:
            decoder = vosk.KaldiRecognizer(model, SAMPLE_RATE)
            decoder.SetMaxAlternatives(5)
            decoder.AcceptWaveform(clip)
            print("Alternatives", phrase, decoder.FinalResult().replace("\n", " "))
        if (DEFAULT_CONTROLS / "graph/HCLr.fst").exists():
            for clip in clips:
                decoder = vosk.KaldiRecognizer(
                    model, SAMPLE_RATE, json.dumps(grammar, ensure_ascii=False)
                )
                decoder.SetWords(True)
                decoder.AcceptWaveform(clip)
                print("Control", phrase, decoder.FinalResult().replace("\n", " "))
        words = [recognize(clip) for clip in clips]
        results = [_control(text) for text in words]
        print(f"Synthetic Vosk «{phrase}» {words} expected {expected}, got {results}")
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
