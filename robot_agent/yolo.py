"""Decode the full YOLOv8s ONNX exports, before any Hailo-specific processing."""

from dataclasses import dataclass

import numpy as np

from robot_agent.objects import Box, Item, Pose

SIZE = 640
_ANCHORS = 8400
_MIN_ITEM = 0.50
_MIN_PERSON = 0.40
_MIN_POINT = 0.55
_NMS_IOU = 0.70
_MAX_CANDIDATES = 512

# Zero-based COCO indices. Other non-person detections can still create
# ambiguity, but they can never supply a spoken answer.
LABELS = {
    25: "парасоля",
    26: "сумка",
    32: "м'яч",
    39: "пляшка",
    40: "келих",
    41: "чашка",
    42: "виделка",
    43: "ніж",
    44: "ложка",
    45: "миска",
    46: "банан",
    47: "яблуко",
    48: "сендвіч",
    49: "апельсин",
    51: "морква",
    64: "комп'ютерна миша",
    65: "пульт",
    66: "клавіатура",
    67: "телефон",
    73: "книжка",
    76: "ножиці",
    77: "плюшевий ведмедик",
    79: "зубна щітка",
}


@dataclass(frozen=True)
class Transform:
    width: int
    height: int
    left: int
    top: int

    def point(self, x, y) -> tuple[float, float]:
        """Undo the actual rounded resize and padding, without mirroring."""
        return (float(x) - self.left) / self.width, (float(y) - self.top) / self.height


def preprocess(cv, image: np.ndarray) -> tuple[np.ndarray, Transform]:
    """Letterbox a BGR camera frame once for both CPU models."""
    if (
        image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or not image.size
    ):
        raise ValueError("Expected a non-empty BGR camera frame.")
    h, w = image.shape[:2]
    scale = SIZE / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - width) // 2, (SIZE - height) // 2
    canvas = np.full((SIZE, SIZE, 3), 114, dtype=np.uint8)
    resized = cv.resize(image, (width, height))
    canvas[top : top + height, left : left + width] = resized[:, :, ::-1]
    tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1), dtype=np.float32)
    tensor /= 255.0
    return tensor[None], Transform(width, height, left, top)


def _nms(boxes, scores, classes):
    """Suppress duplicates of the same class only. Preserve competing labels."""
    x1, y1, x2, y2 = boxes.T
    area = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    while order.size:
        i, rest = order[0], order[1:]
        yield i
        w = np.minimum(x2[i], x2[rest]) - np.maximum(x1[i], x1[rest])
        h = np.minimum(y2[i], y2[rest]) - np.maximum(y1[i], y1[rest])
        overlap = w.clip(min=0) * h.clip(min=0)
        union = area[i] + area[rest] - overlap
        order = rest[(classes[i] != classes[rest]) | (overlap <= _NMS_IOU * union)]


def _candidates(output: np.ndarray, *, pose: bool):
    channels = 56 if pose else 84
    if (
        output.shape != (1, channels, _ANCHORS)
        or output.dtype != np.float32
        or not np.isfinite(output).all()
    ):
        raise ValueError("Unexpected YOLO output.")
    rows = output[0].T
    # Both exports already decode xywh and apply sigmoid. There is no separate
    # objectness score. Pose adds 17 keypoint triplets after person confidence.
    probabilities = rows[:, 4:5] if pose else rows[:, 4:]
    if probabilities.min() < 0 or probabilities.max() > 1:
        raise ValueError("Invalid YOLO confidence.")
    scores = probabilities.max(axis=1)
    selection = scores >= (_MIN_PERSON if pose else _MIN_ITEM)
    rows = rows[selection]
    if len(rows) > _MAX_CANDIDATES or (rows[:, 2:4] <= 0).any():
        raise ValueError("Unusable YOLO detections.")
    selected = probabilities[selection]
    classes = selected.argmax(axis=1)
    # Conflicting classes for the same anchor cannot supply a name.
    classes[(selected >= _MIN_ITEM).sum(axis=1) > 1] = -1
    center, radius = rows[:, :2], rows[:, 2:4] / 2
    boxes = np.column_stack((center - radius, center + radius))
    for i in _nms(boxes, scores[selection], classes):
        yield classes[i], boxes[i], rows[i]


def decode_items(output: np.ndarray, transform: Transform) -> list[Item]:
    items = []
    for category, corners, _ in _candidates(output, pose=False):
        if category == 0:  # Person. Only the pose model can attribute an arm.
            continue
        x1, y1 = transform.point(*corners[:2])
        x2, y2 = transform.point(*corners[2:])
        if x2 <= 0 or y2 <= 0 or x1 >= 1 or y1 >= 1:
            continue
        visible = 0 < x1 and 0 < y1 and x2 < 1 and y2 < 1
        box = Box(max(0, x1), max(0, y1), min(1, x2), min(1, y2))
        items.append(Item(box, LABELS.get(category, "") if visible else ""))
    return items


def _pose(points, transform: Transform) -> Pose:
    if points[:, 2].min() < 0 or points[:, 2].max() > 1:
        raise ValueError("Invalid YOLO keypoint confidence.")

    def point(index):
        x, y, confidence = points[index]
        u, v = transform.point(x, y)
        if confidence >= _MIN_POINT and 0 < u < 1 and 0 < v < 1:
            return u, v
        return None

    def arm(index):
        elbow, wrist = point(index), point(index + 2)
        return (elbow, wrist) if elbow and wrist else None

    # COCO keypoints: nose 0, left/right elbow 7/8 and wrist 9/10.
    return Pose(point(0), (arm(7), arm(8)))


def decode_poses(output: np.ndarray, transform: Transform) -> list[Pose]:
    return [
        _pose(row[5:].reshape(17, 3), transform)
        for _, _, row in _candidates(output, pose=True)
    ]
