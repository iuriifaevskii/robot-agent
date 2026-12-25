#!/usr/bin/env bash
# Run in the existing hands-free voice environment. No microphone or camera.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -r requirements-speaker.txt
mkdir -p .voice-models
python - <<'PYTHON'
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from robot_agent.speaker import WEIGHTS, SpeakerModel

urls = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
    "speaker-recongition-models/wespeaker_en_voxceleb_resnet34_LM.onnx",
    "https://huggingface.co/onnx-community/pyannote-segmentation-3.0/"
    "resolve/main/onnx/model.onnx",
)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


for (path, expected), url in zip(WEIGHTS, urls, strict=True):
    if path.is_file() and digest(path) == expected:
        continue
    with TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "-o", tmp, url], check=True
        )
        if digest(tmp) != expected:
            raise SystemExit(f"Unexpected checksum for {path.name}.")
        tmp.replace(path)

SpeakerModel()
print("Speaker models ready. No voice enrolled.")
PYTHON
