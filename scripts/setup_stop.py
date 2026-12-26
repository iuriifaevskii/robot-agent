"""Build a small local stop reference from the installed Ukrainian Piper voice."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot_agent.stop_word import CONTRAST, DEFAULT_PATH, POSITIVE, features, load_stop
from robot_agent.voice import DEFAULT_PIPER_MODEL, LocalVoice


def _example(voice, source, phrase):
    # Piper varies the duration and can omit the leading silence. Supply
    # one quiet analysis frame at each end, as in a real pre-rolled clip.
    quiet = bytes(800)
    for _ in range(3):
        voice.synthesize(phrase, source)
        pcm = subprocess.check_output(
            ["sox", str(source), "-r", "16000", "-c", "1", "-L", "-t", "s16", "-"]
        )
        word = features(quiet + pcm + quiet)
        if word is not None:
            return word
    raise SystemExit(f"Could not isolate synthetic '{phrase}' after three attempts.")


def main():
    if load_stop() is not None:
        return
    if not DEFAULT_PIPER_MODEL.is_file():
        print("No default Ukrainian Piper voice. Keeping Vosk-only controls.")
        return
    voice = LocalVoice()
    with TemporaryDirectory(dir=DEFAULT_PATH.parent) as tmp:
        source = Path(tmp) / "speech.wav"
        words = [_example(voice, source, phrase) for phrase in (*POSITIVE, *CONTRAST)]
        path = Path(tmp) / DEFAULT_PATH.name
        np.save(path, words, allow_pickle=False)
        if load_stop(path) is None:
            raise SystemExit("Invalid synthetic stop references.")
        path.replace(DEFAULT_PATH)
    print("Synthetic stop references ready.")


if __name__ == "__main__":
    main()
