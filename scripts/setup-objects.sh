#!/usr/bin/env bash
# Run in the registered voice environment. Downloads happen only here.
set -euo pipefail
cd "$(dirname "$0")/.."
python - <<'PYTHON'
import hashlib
import subprocess
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort

from robot_agent.face_watch import FRAME_MAX_AGE
from robot_agent.objects import BURST, Box
from robot_agent.objects_runtime import CPU_THREADS, DETECTOR, POSE, ObjectModels, verified_bytes

# Hailo Model Zoo v2.20.0, full ONNX exports before device-specific processing.
base = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/"
sources = (
    (DETECTOR, "ObjectDetection/Detection-COCO/yolo/yolov8s/2023-02-02/yolov8s.zip"),
    (POSE, "PoseEstimation/yolov8/yolov8s/pretrained/2023-06-11/yolov8s_pose.zip"),
)
root = Path(".vision-models")
root.mkdir(exist_ok=True)
with TemporaryDirectory(dir=root) as folder:
    staging = Path(folder)
    for (name, expected), url in sources:
        local = root / name
        if local.is_file():
            try:
                (staging / name).write_bytes(verified_bytes(local, expected))
            except ValueError:
                pass
            else:
                continue
        archive = staging / "download.zip"
        subprocess.run(
            ["curl", "-fsSL", "--retry", "2", "--max-time", "180", "--max-filesize",
             "80000000", "-o", archive, base + url], check=True
        )
        with zipfile.ZipFile(archive) as source:
            if source.getinfo(name).file_size > 60_000_000:
                raise SystemExit(f"Unexpected model size for {name}.")
            data = source.read(name)
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"Unexpected checksum for {name}.")
        (staging / name).write_bytes(data)
        del data

    models = ObjectModels(staging)
    image = np.zeros((360, 640, 3), dtype=np.uint8)
    face = Box(.4, .1, .6, .3)
    print(f"OpenCV {cv2.__version__} / ONNX Runtime {ort.__version__} CPU threads={CPU_THREADS}")
    for held in [False, True]:
        if held:
            models.load_pose()
        elapsed = []
        for _ in range(BURST):
            start = perf_counter()
            scene = models.observe(image, face, held, lambda: None)
            elapsed.append(perf_counter() - start)
            if scene.items or scene.poses:
                raise SystemExit("Unexpected detection on a blank image.")
        frames = ", ".join(f"{seconds*1000:.0f}" for seconds in elapsed)
        print(f"Synthetic inference, pose={held}: {sum(elapsed)*1000:.0f} ms ({frames} ms)")
        if max(elapsed) >= FRAME_MAX_AGE:
            mode = "In-hand" if held else "Presented"
            print(f"Warning: {mode} inference exceeded {FRAME_MAX_AGE*1000:.0f} ms on "
                  "one or more frames. Expect refusals. Reduce CPU load and check again.")
    for (name, _), _ in sources:
        (staging / name).replace(root / name)
print("Object weights verified. Try python -m robot_agent --registered")
PYTHON
