"""Compare local consented images grouped by person. Outputs aggregates only."""

import argparse
import json
import os
import resource
import sys
from itertools import combinations
from pathlib import Path
from statistics import median
from time import perf_counter

from robot_agent.camera import PreviewError

_MAX_IMAGES = 64
_MAX_BYTES = 10 * 1024 * 1024
_SUFFIXES = {".jpg", ".jpeg", ".png"}


def _images(root: Path):
    count = 0
    for group, folder in enumerate(root.iterdir()):
        if folder.is_symlink() or not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.suffix.lower() not in _SUFFIXES:
                continue
            if path.is_symlink() or not path.is_file():
                continue
            count += 1
            if count > _MAX_IMAGES:
                raise PreviewError(f"Use at most {_MAX_IMAGES} images.")
            with path.open("rb") as image:
                yield group, image.read(_MAX_BYTES + 1)


def _distribution(values):
    if not values:
        return None
    return {"min": min(values), "median": median(values), "max": max(values)}


def evaluate(root, model, decode, similarity, threshold):
    """Measure all unordered image pairs, excluding failures to extract a face."""
    samples = []
    latencies = []
    rejected = 0
    for group, data in _images(root):
        frame = decode(data) if 0 < len(data) <= _MAX_BYTES else None
        if frame is None:
            rejected += 1
            continue
        start = perf_counter()
        feature = model.extract(frame)
        latencies.append((perf_counter() - start) * 1000)
        if feature is None:
            rejected += 1
        else:
            samples.append((group, feature))

    same, different = [], []
    for (first, a), (second, b) in combinations(samples, 2):
        scores = same if first == second else different
        scores.append(similarity(a, b))

    # No comparison available must not look like a zero error rate.
    false_accepts = sum(score >= threshold for score in different)
    false_rejects = sum(score < threshold for score in same)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "usable_images": len(samples),
        "rejected_images": rejected,
        "extraction_ms": _distribution(latencies),
        "peak_rss_mib": peak / (1024**2 if sys.platform == "darwin" else 1024),
        "pairwise_threshold": threshold,
        "same_pairs": len(same),
        "same_scores": _distribution(same),
        "different_pairs": len(different),
        "different_scores": _distribution(different),
        "false_accepts": false_accepts,
        "false_rejects": false_rejects,
        "far": false_accepts / len(different) if different else None,
        "frr": false_rejects / len(same) if same else None,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="one subfolder per person")
    parser.add_argument(
        "--consent", action="store_true", help="all people agreed to this evaluation"
    )
    args = parser.parse_args(argv)
    if not args.consent:
        parser.error("Explicit consent from every participant is required.")

    # Set OpenCV's decoder limit before loading it in this standalone process.
    os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = "12000000"
    try:
        import cv2
        import numpy as np

        from robot_agent.faces import MIN_SCORE, PIPELINE, FaceModel, similarity
    except (ImportError, OSError):
        parser.error("Install the local face tools before running this evaluation.")

    def decode(data):
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)

    try:
        model = FaceModel(cv2)
        report = evaluate(args.directory, model, decode, similarity, MIN_SCORE)
    except (OSError, PreviewError, cv2.error, ValueError):
        parser.error("Check the local models and input images (max 64, 12 MP each).")
    report.update(pipeline=PIPELINE, platform=sys.platform, opencv=cv2.__version__)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
    if not report["same_pairs"] or not report["different_pairs"]:
        parser.error("Provide enough usable images for same and different pairs.")


if __name__ == "__main__":
    main()
