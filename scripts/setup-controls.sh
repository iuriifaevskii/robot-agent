#!/usr/bin/env bash
# Run once after voice setup. No microphone or credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
python=${CONTROL_PYTHON:-.venv/bin/python}
"$python" -m pip install -r requirements-controls.txt
"$python" - <<'PYTHON'
import hashlib
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from robot_agent.local_controls import DEFAULT_CONTROLS, load_controls
from robot_agent.voice import SAMPLE_RATE

url = "https://alphacephei.com/vosk/models/vosk-model-small-uk-v3-small.zip"
sha256 = "ee05b6a8c796c53c61cd1c821d38e897e5bd67b4d691d8797ec8f9e5100d4247"


def check(path):
    recognize = load_controls(path, "uk", lambda message: None)
    if recognize is None or recognize(bytes(2 * SAMPLE_RATE // 4)) != "":
        raise SystemExit("Vosk local controls failed the silence check.")


target = DEFAULT_CONTROLS
if target.exists():
    check(target)
else:
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        archive = Path(folder) / "model.zip"
        subprocess.run(
            ["curl", "-fsSL", "--retry", "3", "--max-time", "300",
             "--max-filesize", "143914407", "-o", archive, url], check=True
        )
        with archive.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != sha256:
                raise SystemExit("Unexpected Ukrainian Vosk model checksum.")
        with ZipFile(archive) as model:
            model.extractall(folder)
        extracted = Path(folder) / target.name
        check(extracted)
        extracted.rename(target)
print("Ukrainian Vosk local controls ready.")
PYTHON
"$python" -m scripts.setup_stop
