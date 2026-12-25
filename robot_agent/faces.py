"""Local YuNet and SFace inference, separate from chat and profile access."""

import math
from pathlib import Path

from robot_agent.camera import PreviewError, load_detector, resize_frame, verify_model

_MODEL = Path(".vision-models/face_recognition_sface_2021dec.onnx")
_DIGEST = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
PIPELINE = "yunet-2023mar+sface-2021dec-fp32:bgr-640-align112-l2-v1"
DIMENSION = 128
SAMPLES = 5
# Experimental gates. Validate on the target cameras before enabling any access.
MIN_SCORE = 0.50
MIN_GAP = 0.08
MIN_CONSISTENCY = 0.55
Vector = tuple[float, ...]


def normalize(values) -> Vector:
    vector = tuple(float(x) for x in values)
    length = math.hypot(*vector)
    if len(vector) != DIMENSION or not math.isfinite(length) or length < 1e-8:
        raise PreviewError("Invalid SFace feature. Check the local model.")
    return tuple(x / length for x in vector)


def similarity(a: Vector, b: Vector) -> float:
    """Cosine similarity of unit SFace features."""
    return math.sumprod(a, b)


def reference(samples: list[Vector]) -> Vector:
    """Require consistent observations, even if two faces shared a track ID."""
    if len(samples) != SAMPLES:
        raise PreviewError("Incomplete capture.")
    for index, sample in enumerate(samples):
        if any(similarity(sample, old) < MIN_CONSISTENCY for old in samples[:index]):
            raise PreviewError("Inconsistent face samples. Please try again.")
    return normalize(map(sum, zip(*samples, strict=True)))


def match(samples: list[Vector], known: dict[str, Vector]) -> str | None:
    """Every observation must independently pick the same distinct winner."""
    reference(samples)
    winner = None
    for sample in samples:
        scores = sorted(
            ((similarity(sample, vector), key) for key, vector in known.items()),
            reverse=True,
        )
        if not scores or scores[0][0] < MIN_SCORE:
            return None
        if len(scores) > 1 and scores[0][0] - scores[1][0] < MIN_GAP:
            return None
        if winner is not None and scores[0][1] != winner:
            return None
        winner = scores[0][1]
    return winner


class FaceModel:
    def __init__(self, cv, model_path: Path = _MODEL, detector=None):
        verify_model(model_path, _DIGEST, "SFace")
        self.cv = cv
        self.detector = detector if detector is not None else load_detector(cv)
        self.encoder = cv.FaceRecognizerSF.create(str(model_path), "")

    def observe(self, frame):
        """Return the unmirrored detection image and complete YuNet rows."""
        image = resize_frame(self.cv, frame)
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, rows = self.detector.detect(image)
        return image, [] if rows is None else rows

    def feature(self, image, row) -> Vector | None:
        x, y, w, h = row[:4]
        height, width = image.shape[:2]
        if (
            row[-1] < 0.9
            or min(w, h) < 80
            or min(x, y) < 0
            or x + w > width
            or y + h > height
        ):
            return None
        aligned = self.encoder.alignCrop(image, row)
        gray = self.cv.cvtColor(aligned, self.cv.COLOR_BGR2GRAY)
        if not 35 <= gray.mean() <= 225:
            return None
        if self.cv.Laplacian(gray, self.cv.CV_64F).var() < 40:
            return None
        return normalize(self.encoder.feature(aligned).ravel())

    def extract(self, frame) -> Vector | None:
        image, rows = self.observe(frame)
        return self.feature(image, rows[0]) if len(rows) == 1 else None
