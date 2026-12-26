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


def _features(samples):
    import numpy as np

    samples = samples[:SAMPLE_RATE] / max(samples.max(), 1)
    frames = np.lib.stride_tricks.sliding_window_view(
        np.pad(samples, (0, SAMPLE_RATE - samples.size)), 480
    )[::320]
    spectrum = abs(np.fft.rfft(frames * np.hanning(481)[:-1], n=512))

    def mel(hz):
        return np.log1p(hz / 700)

    edges = np.linspace(mel(20), mel(4000), 42)
    frequencies = mel(np.fft.rfftfreq(512, 1 / SAMPLE_RATE))[:, None]
    weights = np.maximum(0, 1 - abs(frequencies - edges[1:-1]) / (edges[1] - edges[0]))
    log_mel = np.log(spectrum @ weights + 1e-6)
    angles = np.pi / 40 * (np.arange(40)[:, None] + 0.5) * np.arange(10)
    return (log_mel @ np.cos(angles) * np.sqrt(2 / 40)).astype(np.float32)


def _classifier():
    import hashlib
    import json
    from urllib.request import urlopen

    import onnxruntime as ort

    name = "ketiswp/mlcommons-DS-CNN-SpeechCommands-fp32-onnx"
    with urlopen(f"https://huggingface.co/api/models/{name}?blobs=true", timeout=20) as r:
        info = json.load(r)
    sha = info["sha"]
    target = next(f for f in info["siblings"] if f["rfilename"] == "model.onnx")
    print("DS-CNN", sha, target)
    url = f"https://huggingface.co/{name}/resolve/{sha}/model.onnx"
    with urlopen(url, timeout=20) as r:
        data = r.read(200000)
    if hashlib.sha256(data).hexdigest() != target["lfs"]["sha256"]:
        raise ValueError("Unexpected model")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])
    spec = session.get_inputs()[0]
    print("Input", spec.name, spec.shape, spec.type)

    def scores(x):
        return session.run(None, {spec.name: _features(x).reshape(spec.shape)})[0][0]

    return scores


def _variations(phrase, clip, scores):
    import numpy as np

    samples = np.frombuffer(clip, "<i2").astype(float)
    speech = np.flatnonzero(abs(samples) > abs(samples).max() * 0.035)
    if not speech.size:
        return
    short = samples[max(0, speech[0] - 1400) : speech[-1] + 800]
    if short.size > SAMPLE_RATE:
        return
    results = []
    for rate in (1, 0.9, 1.12):
        pcm = np.interp(np.arange(0, short.size, rate), np.arange(short.size), short)
        for lead in (0, 1600, 3200):
            values = scores(np.pad(pcm, (lead, 0)))
            results.append((int(values.argmax()), round(float(values[7]), 3)))
    print("DS-CNN", phrase, results)


def _compare(voice, directory, cases, recognize):
    scores = _classifier()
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
        "Хлопок",
        "Стопа",
        "Стою",
        "Суп",
        "Сотня",
        "Степ",
        "Столик",
        "Дякую",
    )
    cases += tuple((w, "unrelated") for w in negatives)
    cases += (("Стоп", "stop"),) * 4
    detected = 0
    for phrase, expected in cases:
        with TemporaryDirectory(dir=directory) as tmp:
            speech = _synthesize(voice, Path(tmp), phrase)
            clips = _detect(speech, short_reply=expected in {"yes", "no"})
        detected += len(clips)
        for clip in clips:
            _variations(phrase, clip, scores)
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
