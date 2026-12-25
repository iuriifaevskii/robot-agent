"""Check local speaker verification. Retain only aggregate measurements."""

import argparse
import json
import resource
import subprocess
import sys
from statistics import median
from time import monotonic, perf_counter, process_time

from robot_agent import speaker
from robot_agent.camera import PreviewError
from robot_agent.detection import DEFAULT_VAD, Detection
from robot_agent.duplex import microphone
from robot_agent.voice import DEFAULT_PIPER_MODEL, VoiceError

_TRIALS = {
    "owner": "Owner alone, a new full sentence.",
    "bystander": "Second participant alone, a full sentence.",
    "overlap": "Both participants, different sentences at the same time.",
    "short": "Owner, only the wake word.",
    "playback": "Play a consented owner recording from a second device.",
}
_ENROLL = "Owner alone, speak a different sentence for 3 to 5 seconds."


def _live(capture, prompt):
    sys.stderr.write(f"{prompt} Start now.\n")
    sys.stderr.flush()
    capture.discard()
    deadline = monotonic() + 20
    item = capture.next_clip(20)
    if not item or not item[0] or item[1] or monotonic() > deadline:
        raise VoiceError("Missing or unusable clip.")
    return item[0]


def _trial(model, anchor, pcm):
    try:
        return bool(speaker.matches(anchor, model.sample(pcm)))
    except speaker.UnclearSpeech:
        return False


def evaluate(model, anchor, read, rounds):
    """FAR uses only bystanders. Count mixed speech, wake and replay separately."""
    counts = {name: 0 for name in _TRIALS}
    wall, cpu = [], []
    for _ in range(rounds):
        for name in counts:
            pcm = read(name)
            start, before = perf_counter(), process_time()
            counts[name] += _trial(model, anchor, pcm)
            del pcm
            cpu.append((process_time() - before) * 1000)
            wall.append((perf_counter() - start) * 1000)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "platform": sys.platform,
        "checks": len(wall),
        "trials_per_case": rounds,
        "accepted": counts,
        "false_accepts": counts["bystander"],
        "false_rejects": rounds - counts["owner"],
        "far": counts["bystander"] / rounds,
        "frr": (rounds - counts["owner"]) / rounds,
        "timing": "checks only, excluding capture, synthesis and enrollment",
        "median_wall_ms": median(wall),
        "max_wall_ms": max(wall),
        "median_process_cpu_ms": median(cpu),
        "peak_process_rss_mib": peak / (1024**2 if sys.platform == "darwin" else 1024),
    }


def _session(model, rounds):
    with microphone(Detection(), DEFAULT_VAD) as capture:
        samples = [model.sample(_live(capture, _ENROLL)) for _ in range(3)]
        anchor = speaker.reference(samples)
        return evaluate(
            model, anchor, lambda name: _live(capture, _TRIALS[name]), rounds
        )


def _render(text, voice=0):
    """Use only generated text with the two built-in Ukrainian Piper speakers."""
    command = [
        sys.executable,
        "-m",
        "piper_tts",
        "-m",
        str(DEFAULT_PIPER_MODEL),
        "-s",
        str(voice),
        "--noise-scale",
        "0",
        "--noise-w-scale",
        "0",
        "-f",
        "-",
    ]
    wav = subprocess.check_output(command, input=text.encode(), timeout=60)
    convert = [
        "sox",
        "-t",
        "wav",
        "-",
        "-r",
        "16000",
        "-c",
        "1",
        "-b",
        "16",
        "-e",
        "signed-integer",
        "-L",
        "-t",
        "raw",
        "-",
    ]
    return subprocess.check_output(convert, input=wav, timeout=10)


def _synthetic(model):
    """One synthetic anchor exercises inference without real enrollment or devices."""
    import numpy as np

    base = _render("сьогодні вранці ми вирушили на прогулянку до старого парку.")
    anchor = model.sample(base)
    text = "підкажи мені будь ласка коли наступний потяг до великого міста."
    owner, other = _render(text), _render(text, 1)
    size = min(len(owner), len(other)) // 2
    first = np.frombuffer(owner, "<i2", size).astype(np.int32)
    second = np.frombuffer(other, "<i2", size)
    cases = {
        "owner": owner,
        "bystander": other,
        "overlap": ((first + second) // 2).astype("<i2").tobytes(),
        "short": _render("робот."),
        "playback": base,
    }
    return evaluate(model, anchor, cases.__getitem__, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--consent", action="store_true", help="all participants agreed to live tests"
    )
    mode.add_argument(
        "--synthetic", action="store_true", help="use two Piper voices without a mic"
    )
    parser.add_argument("--rounds", type=int, default=1, help="live trials per case")
    args = parser.parse_args(argv)
    if args.rounds < 1 or (args.synthetic and args.rounds != 1):
        parser.error("Use positive live rounds or one synthetic round.")
    try:
        model = speaker.SpeakerModel()
        if args.synthetic:
            report = _synthetic(model)
            report["mode"] = "synthetic, one anchor, no live accuracy estimate"
        else:
            report = _session(model, args.rounds)
            report["mode"] = "live, three enrollment clips, microphone and VAD active"
    except (ImportError, OSError, PreviewError, VoiceError, subprocess.SubprocessError):
        parser.error("Check local models, audio input and clean enrollment speech.")
    except KeyboardInterrupt:
        parser.error("Evaluation interrupted.")
    report["pipeline"] = speaker.PIPELINE
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
