"""Build a small local stop reference from the installed Ukrainian Piper voice."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from robot_agent.stop_word import CONTRAST, DEFAULT_PATH, POSITIVE, features, load_stop
from robot_agent.voice import DEFAULT_PIPER_MODEL, LocalVoice


def main():
    if load_stop() is not None:
        return
    if not DEFAULT_PIPER_MODEL.is_file():
        print("No default Ukrainian Piper voice. Keeping Vosk-only controls.")
        return
    voice = LocalVoice()
    with TemporaryDirectory(dir=DEFAULT_PATH.parent) as tmp:
        source = Path(tmp) / "speech.wav"
        words = []
        for phrase in (*POSITIVE, *CONTRAST):
            voice.synthesize(phrase, source)
            pcm = subprocess.check_output(
                ["sox", str(source), "-r", "16000", "-c", "1", "-L", "-t", "s16", "-"]
            )
            word = features(pcm)
            if word is None:
                raise SystemExit("Could not isolate a synthetic control word.")
            words.append(word)
        path = Path(tmp) / DEFAULT_PATH.name
        np.save(path, words, allow_pickle=False)
        path.replace(DEFAULT_PATH)
    print("Synthetic stop references ready.")


if __name__ == "__main__":
    main()
