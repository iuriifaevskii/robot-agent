"""Short-lived visual tracks for the preview. A box cannot establish identity."""

from collections import Counter
from itertools import count

Box = tuple[int, int, int, int]  # x, y, width, height
_MIN_IOU = 0.25
_HOLD_SECONDS = 0.75
_STABLE_FRAMES = 3
_MAX_TRACKS = 32


def _overlaps(a: Box, b: Box) -> bool:
    x, y, w, h = a
    u, v, s, t = b
    width = max(0, min(x + w, u + s) - max(x, u))
    height = max(0, min(y + h, v + t) - max(y, v))
    intersection = width * height
    return intersection >= _MIN_IOU * (w * h + s * t - intersection)


class FaceTracker:
    """Keep a provisional focus only while the geometry is unambiguous."""

    def __init__(self) -> None:
        self._ids = count(1)
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, tuple[Box, float]] = {}
        self._candidate: int | None = None
        self._streak = 0
        self.focus_id: int | None = None
        self.status = "IDLE"

    def update(self, boxes: list[Box], now: float) -> dict[int, Box]:
        """Associate by mutual unique overlap. Time is in monotonic seconds."""
        recent = {
            key: track
            for key, track in self._tracks.items()
            if now - track[1] < _HOLD_SECONDS
        }
        candidates = [
            [key for key, (old, _) in recent.items() if _overlaps(old, box)]
            for box in boxes
        ]
        claims = Counter(key for keys in candidates for key in keys)
        visible = {}
        for box, keys in zip(boxes, candidates, strict=True):
            unique = len(keys) == 1 and claims[keys[0]] == 1
            visible[keys[0] if unique else next(self._ids)] = box

        # Keep missed boxes briefly. Retire conflicting IDs instead of guessing.
        tracks = {key: (box, now) for key, box in visible.items()}
        tracks.update((key, old) for key, old in recent.items() if key not in claims)
        self._tracks = dict(list(tracks.items())[:_MAX_TRACKS])
        self._update_focus(visible, claims)
        return visible

    def _update_focus(self, visible: dict[int, Box], claims: Counter[int]) -> None:
        if not self._tracks:
            self.reset()
        elif self.focus_id is not None:
            if self.focus_id not in self._tracks:
                self.status = "UNCERTAIN" if self.focus_id in claims else "LOST"
                self.focus_id = None
            else:
                self.status = "TRACKING" if self.focus_id in visible else "MISSING"
        elif self.status not in ("UNCERTAIN", "LOST"):
            self._acquire(visible)

    def _acquire(self, visible: dict[int, Box]) -> None:
        if len(self._tracks) != 1 or not visible:
            self._candidate = None
            self._streak = 0
            self.status = "MULTIPLE" if visible else "IDLE"
            return
        key = next(iter(visible))
        self._streak = self._streak + 1 if self._candidate == key else 1
        self._candidate = key
        self.status = "ACQUIRING"
        if self._streak >= _STABLE_FRAMES:
            self.focus_id = key
            self.status = "TRACKING"
