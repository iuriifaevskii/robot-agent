"""Decide one question from unmirrored, normalized observations of one burst."""

from dataclasses import dataclass, field
from itertools import combinations
from math import dist, hypot

BURST = 3
_GRIP_DRIFT = 0.025
Point = tuple[float, float]
Arm = tuple[Point, Point]  # elbow, wrist


@dataclass(frozen=True)
class Observation:
    """Only the label can enter conversation. Target geometry stays local."""

    reply: str
    label: str | None = None
    target: tuple[float, "Box"] | None = field(default=None, repr=False)


_PRESENT = Observation("Потримай один предмет по центру кадру й запитай ще раз.")
_SHOW_HAND = Observation(
    "Покажи лікоть, зап'ясток та один предмет разом. Запитай ще раз."
)
_MOVE = Observation(
    "Запитай ще раз. Після підказки спробуй посунути руку разом із предметом."
)


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> Point:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    @property
    def size(self) -> Point:
        return self.x2 - self.x1, self.y2 - self.y1

    def contains(self, point: Point | None) -> bool:
        if point is None:
            return False
        x, y = point
        return self.x1 < x < self.x2 and self.y1 < y < self.y2


@dataclass(frozen=True)
class Item:
    box: Box
    label: str  # Ukrainian noun, or empty for an unsupported category


@dataclass(frozen=True)
class Pose:
    nose: Point | None
    arms: tuple[Arm | None, Arm | None]  # fixed left and right slots


@dataclass(frozen=True)
class Scene:
    face: Box
    items: list[Item]
    poses: list[Pose]
    stamp: float | None = None


_FRAME = Box(0, 0, 1, 1)
_GUIDE = Box(0.30, 0.30, 0.70, 0.70)


def _consistent(items: list[Item]) -> bool:
    """Keep unsupported and cropped candidates in the ambiguity check."""
    if not items or not items[0].label:
        return False
    for item in items:
        box = item.box
        if not (
            item.label == items[0].label
            and 0 < box.x1 < box.x2 < 1
            and 0 < box.y1 < box.y2 < 1
            and min(box.size) >= 0.03
        ):
            return False
    sizes = zip(*(item.box.size for item in items), strict=True)
    return all(max(side) <= 1.5 * min(side) for side in sizes)


def _identified(item: Item, stamp: float | None) -> Observation:
    target = None if stamp is None else (stamp, item.box)
    return Observation(f"Схоже, це {item.label}.", item.label, target)


def _presented(scenes: list[Scene]) -> Observation:
    items = []
    for scene in scenes:
        central = [item for item in scene.items if _GUIDE.contains(item.box.center)]
        if len(central) != 1:
            return _PRESENT
        items.extend(central)
    pairs = combinations((item.box.center for item in items), 2)
    if _consistent(items) and all(dist(a, b) <= 0.05 for a, b in pairs):
        return _identified(items[-1], scenes[-1].stamp)
    return _PRESENT


def _near(arm: Arm, box: Box) -> bool:
    """Scale reach to this forearm. A large box behind a wrist is not enough."""
    elbow, wrist = arm
    length = dist(elbow, wrist)
    x, y = wrist
    dx = max(0, box.x1 - x, x - box.x2)
    dy = max(0, box.y1 - y, y - box.y2)
    return (
        _FRAME.contains(elbow)
        and _FRAME.contains(wrist)
        and length >= 0.05
        and hypot(dx, dy) <= 0.45 * length
        and dist(wrist, box.center) <= length
    )


@dataclass(frozen=True)
class _Candidate:
    item: Item
    side: int
    wrist: Point
    face: Point


def _candidate(scene: Scene) -> _Candidate | None:
    owners = [pose for pose in scene.poses if scene.face.contains(pose.nose)]
    if len(owners) != 1:
        return None
    choices = [
        _Candidate(item, side, arm[1], scene.face.center)
        for side, arm in enumerate(owners[0].arms)
        if arm
        for item in scene.items
        if _near(arm, item.box)
    ]
    if len(choices) != 1:
        return None
    choice = choices[0]
    for pose in scene.poses:
        if pose is not owners[0] and any(
            arm and _near(arm, choice.item.box) for arm in pose.arms
        ):
            return None
    return choice


def _offset(a: Point, b: Point) -> Point:
    return a[0] - b[0], a[1] - b[1]


def _together(choices: list[_Candidate]) -> bool:
    """Require a shared movement, discounting a shift of the whole scene."""
    moved = False
    for a, b in combinations(choices, 2):
        hand = _offset(a.wrist, b.wrist)
        item = _offset(a.item.box.center, b.item.box.center)
        if dist(hand, item) > _GRIP_DRIFT or hypot(*hand) > 0.30:
            return False
        relative = dist(hand, _offset(a.face, b.face))
        if min(hypot(*hand), hypot(*item), relative) >= 0.04:
            moved = True
    return moved


def decide(scenes: list[Scene], *, held: bool) -> Observation:
    """Abstain if any frame disagrees. Never infer a grasp from proximity."""
    if len(scenes) != BURST:
        return _SHOW_HAND if held else _PRESENT
    if not held:
        return _presented(scenes)
    choices = [c for scene in scenes if (c := _candidate(scene)) is not None]
    items = [c.item for c in choices]
    if (
        len(choices) != BURST
        or len({c.side for c in choices}) != 1
        or not _consistent(items)
    ):
        return _SHOW_HAND
    if not _together(choices):
        return _MOVE
    return _identified(items[-1], scenes[-1].stamp)
