#!/bin/bash
# One-time Mac setup. Do not change the voice agent's Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ! -x .venv-camera/bin/python ]]; then
    python3.12 -m venv .venv-camera
fi
python=.venv-camera/bin/python
"$python" -m pip install -r requirements-camera.txt

mkdir -p .vision-models
model=face_detection_yunet_2023mar.onnx
revision=48b10fa505aeb51fbd127fc60a5c660040e823b7
target=".vision-models/$model"
tmpdir=$(mktemp -d ".vision-models/yunet.XXXXXX")
tmp="$tmpdir/$model"
trap 'rm -f "$tmp"; rmdir "$tmpdir"' EXIT
curl -fsSL --max-time 60 -o "$tmp" \
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/$revision/models/face_detection_yunet/$model"

# Check the download and run real CPU inference before replacing a working model.
"$python" - "$tmp" <<'PY'
import sys
from pathlib import Path

import cv2
import numpy as np

from robot_agent.camera import load_detector

detector = load_detector(cv2, Path(sys.argv[1]))
detector.detect(np.zeros((320, 320, 3), dtype=np.uint8))
PY
mv -f "$tmp" "$target"
echo "Ready. Run .venv-camera/bin/python -m robot_agent.camera"
