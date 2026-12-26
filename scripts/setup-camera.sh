#!/bin/bash
# Desktop preview stays isolated. The Pi robot uses its existing voice venv.
set -euo pipefail
cd "$(dirname "$0")/.."

case "${1:-}" in
    --robot)
        python=.venv/bin/python
        "$python" -m pip install --only-binary=:all: -r requirements-pi-camera.txt
        ;;
    "")
        if [[ ! -x .venv-camera/bin/python ]]; then
            python3.12 -m venv .venv-camera
        fi
        python=.venv-camera/bin/python
        "$python" -m pip install -r requirements-camera.txt
        ;;
    *) echo "Usage: scripts/setup-camera.sh [--robot]" >&2; exit 1 ;;
esac

mkdir -p .vision-models
detector=face_detection_yunet_2023mar.onnx
encoder=face_recognition_sface_2021dec.onnx

# Verify both artifacts and exercise CPU inference before replacing working files.
check_camera_models() {
    "$python" - "$1/$detector" "$1/$encoder" <<'PY'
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
}

if [[ ! -s .vision-models/$detector || ! -s .vision-models/$encoder ]] ||
    ! check_camera_models .vision-models; then
    revision=48b10fa505aeb51fbd127fc60a5c660040e823b7
    base="https://media.githubusercontent.com/media/opencv/opencv_zoo/$revision/models"
    tmpdir=$(mktemp -d ".vision-models/opencv.XXXXXX")
    trap 'rm -f "$tmpdir/$detector" "$tmpdir/$encoder"; rmdir "$tmpdir"' EXIT
    curl -fsSL --retry 3 --max-time 90 -o "$tmpdir/$detector" "$base/face_detection_yunet/$detector"
    curl -fsSL --retry 3 --max-time 180 -o "$tmpdir/$encoder" "$base/face_recognition_sface/$encoder"
    check_camera_models "$tmpdir"
    mv -f "$tmpdir/$detector" ".vision-models/$detector"
    mv -f "$tmpdir/$encoder" ".vision-models/$encoder"
fi
if [[ ${1:-} == --robot ]]; then
    echo "YuNet and SFace ready in the robot environment."
else
    echo "Ready. Run .venv-camera/bin/python -m robot_agent.camera"
fi
