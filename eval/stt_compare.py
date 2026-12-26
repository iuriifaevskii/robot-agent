"""Score 20 approved WAV fixtures locally. Never scans recording directories."""

import argparse
import json
import re
import resource
import sys
import wave
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from dotenv import load_dotenv

from robot_agent.voice import MAX_RECORD_SECONDS, SAMPLE_RATE, LocalVoice, VoiceError


def _clients():
    from robot_agent.cli import _speech_provider, _voice_models

    load_dotenv(".env")
    return LocalVoice(*_voice_models()), _speech_provider


def _words(text):
    return re.findall(r"\w+", text.casefold())


def _read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        if wav.getparams()[:3] != (1, 2, SAMPLE_RATE):
            raise ValueError
        if not 0 < frames <= MAX_RECORD_SECONDS * SAMPLE_RATE:
            raise ValueError
        pcm = wav.readframes(frames)
        if len(pcm) != frames * 2:
            raise ValueError
        return pcm


def _fixtures(directory):
    # Validate the entire set once before any paid request. No arbitrary paths,
    # recorder output, symlinks or unrelated files belong to this allowlist.
    references = directory / "references.txt"
    if directory.is_symlink() or references.is_symlink() or not references.is_file():
        raise ValueError
    if references.stat().st_size > 64 * 1024:
        raise ValueError
    lines = references.read_text(encoding="utf-8").splitlines()
    if len(lines) != 20 or not all(map(_words, lines)):
        raise ValueError
    return [
        (_read(directory / f"sample-{i:02d}.wav"), _words(line))
        for i, line in enumerate(lines, 1)
    ]


def _score(fixtures, local, remote=None):
    elapsed, recognized = [], []
    exact, cost = 0, 0.0
    for pcm, reference in fixtures:
        start = perf_counter()
        if remote is None:
            text = local.transcribe_pcm(pcm)
        else:
            result = remote.transcribe(pcm, lambda: True)
            if not result.estimated_usd:
                # A rejected budget reservation is not a fast network response.
                recognized.append(False)
                continue
            cost += result.estimated_usd
            text = result.text
        elapsed.append(1000 * (perf_counter() - start))
        recognized.append(bool(text))
        exact += _words(text) == reference
    p95 = ceil(len(elapsed) * 0.95) - 1
    report = {
        "exact_matches": exact,
        "skipped": len(fixtures) - len(elapsed),
        "failed": len(elapsed) - sum(recognized),
        "median_ms": round(median(elapsed)) if elapsed else None,
        "p95_ms": round(sorted(elapsed)[p95]) if elapsed else None,
        "estimated_usd": round(cost, 6),
    }
    return report, recognized


def compare(directory, upload):
    fixtures = _fixtures(directory)
    local, provider = _clients()
    remote = provider() if upload else None
    if upload and (not remote or remote.provider != upload or not remote.available):
        raise VoiceError("Check provider configuration.")
    stats, heard = _score(fixtures, local)
    report = {"clips": len(fixtures), "local": stats}
    if remote:
        stats, cloud = _score(fixtures, local, remote)
        stats["local_fallbacks"] = sum(
            ok and not other for ok, other in zip(heard, cloud, strict=True)
        )
        report[remote.provider] = stats
    scopes = (("process", resource.RUSAGE_SELF), ("child", resource.RUSAGE_CHILDREN))
    for label, scope in scopes:
        usage = resource.getrusage(scope)
        report[f"{label}_cpu_s"] = round(usage.ru_utime + usage.ru_stime, 3)
        scale = 1024**2 if sys.platform == "darwin" else 1024
        report[f"{label}_peak_rss_mib"] = round(usage.ru_maxrss / scale, 2)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--consented-upload",
        choices=("openai", "elevenlabs"),
        help="Send 20 approved clips once. All speakers must agree to this paid test.",
    )
    args = parser.parse_args(argv)
    try:
        report = compare(args.directory, args.consented_upload)
    except (OSError, EOFError, ValueError, wave.Error, VoiceError):
        parser.error("Check the approved fixture set, local Whisper and STT settings.")
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
