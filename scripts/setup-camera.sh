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
detector=face_detection_yunet_2023mar.onnx
encoder=face_recognition_sface_2021dec.onnx
revision=48b10fa505aeb51fbd127fc60a5c660040e823b7
base="https://media.githubusercontent.com/media/opencv/opencv_zoo/$revision/models"
tmpdir=$(mktemp -d ".vision-models/opencv.XXXXXX")
trap 'rm -f "$tmpdir/$detector" "$tmpdir/$encoder"; rmdir "$tmpdir"' EXIT
curl -fsSL --max-time 90 -o "$tmpdir/$detector" "$base/face_detection_yunet/$detector"
curl -fsSL --max-time 180 -o "$tmpdir/$encoder" "$base/face_recognition_sface/$encoder"

# Verify both artifacts and exercise CPU inference before replacing working files.
"$python" - "$tmpdir/$detector" "$tmpdir/$encoder" <<'PY'
import sys
from pathlib import Path

import cv2
import numpy as np

from robot_agent.camera import load_detector
from robot_agent.faces import FaceModel, normalize

model = FaceModel(cv2, Path(sys.argv[2]), load_detector(cv2, Path(sys.argv[1])))
frame = np.zeros((320, 320, 3), dtype=np.uint8)
model.observe(frame)
points = [60, 50, 160, 180, 100, 100, 180, 100, 140, 140, 110, 180, 170, 180, 1]
aligned = model.encoder.alignCrop(frame, np.array(points, dtype=np.float32))
normalize(model.encoder.feature(aligned).ravel())
PY
mv -f "$tmpdir/$detector" ".vision-models/$detector"
mv -f "$tmpdir/$encoder" ".vision-models/$encoder"
echo "Ready. Run .venv-camera/bin/python -m robot_agent.camera"
