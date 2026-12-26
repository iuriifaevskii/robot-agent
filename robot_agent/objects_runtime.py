"""Bounded CPU inference on demand. The caller retains all session access."""

import hashlib
import os
import sys
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

from robot_agent.face_watch import FRAME_MAX_AGE, FaceWatch
from robot_agent.interrupt import Interrupted
from robot_agent.objects import BURST, Box, Observation, Scene, continue_glance, decide

# Share a single sequential inference with one helper on multi-core Macs.
CPU_THREADS = 2 if sys.platform == "darwin" and (os.cpu_count() or 1) >= 3 else 1
_ROOT = Path(".vision-models")
DETECTOR = (
    "yolov8s.onnx",
    "b6d61ccf5f18ffd90b8ab5cd4f154f8580757d33bd1c178b830abe432d8ca224",
)
POSE = (
    "yolov8s_pose.onnx",
    "a717661f682d4c4746fe5baff9ef73d651472e62ae13ed825bb1194d7db9965f",
)
UNAVAILABLE = "Локальне розпізнавання предметів зараз недоступне."
_TOO_SLOW = Observation("Забракло часу роздивитися предмет. Запитай ще раз.")
_TIMEOUT = 3.5
_POLL = 0.02
_GLANCE_FRAMES = 4
_GLANCE_SECONDS = 2.0


def _recent(stamp: float) -> bool:
    return 0 <= monotonic() - stamp < FRAME_MAX_AGE


def verified_bytes(path: Path, expected: str) -> bytes:
    with path.open("rb") as source:
        data = source.read(60_000_001)
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected YOLO model checksum.")
    return data


@contextmanager
def _native_call():
    # Native wheels have different exception classes. Keep their diagnostic
    # payload out of logs and never wrap a cancellation or a decision.
    try:
        yield
    except Exception:
        raise ValueError("Local object model unavailable.") from None


def _load(root: Path, model: tuple[str, str]):
    import onnxruntime as ort

    name, expected = model
    data = verified_bytes(root / name, expected)
    with _native_call():
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.log_severity_level = 4
        return ort.InferenceSession(data, options, providers=["CPUExecutionProvider"])


class ObjectModels:
    """Use one tensor for both networks. A presentation needs only the detector."""

    def __init__(self, root: Path = _ROOT):
        self.root = root
        self.detector = _load(root, DETECTOR)
        self.pose = None

    def load_pose(self) -> None:
        if self.pose is None:
            self.pose = _load(self.root, POSE)

    def observe(self, image, face: Box, held: bool, check: Callable[[], None]) -> Scene:
        import cv2

        from robot_agent.yolo import decode_items, decode_poses, preprocess

        with _native_call():
            tensor, transform = preprocess(cv2, image)

        def infer(model):
            check()
            with _native_call():
                return model.run(["output0"], {"images": tensor})[0]

        items = decode_items(infer(self.detector), transform)
        poses = decode_poses(infer(self.pose), transform) if held else []
        return Scene(face, items, poses)


@dataclass
class _Request:
    ready: Event = field(default_factory=Event)
    begin: Event = field(default_factory=Event)
    stop: Event = field(default_factory=Event)
    done: Event = field(default_factory=Event)
    deadline: float = field(default_factory=lambda: monotonic() + _TIMEOUT)
    answer: Observation | None = field(default=None, repr=False)

    def cancelled(self) -> bool:
        return self.stop.is_set() or monotonic() >= self.deadline

    def wait(self, watch: FaceWatch, check_active, cue) -> Observation:
        try:
            while not self.done.wait(_POLL) and not self.cancelled():
                check_active()
                if self.ready.is_set() and not self.begin.is_set():
                    # Only prompt for motion once both models are ready.
                    cue()
                    check_active()
                    self.deadline = monotonic() + _TIMEOUT
                    self.begin.set()
            check_active()
            if not watch.valid():
                raise Interrupted
            if self.cancelled():
                return _TOO_SLOW
            if self.answer is None:
                raise Interrupted
            if self.answer.target and not _recent(self.answer.target[0]):
                return _TOO_SLOW
            return self.answer
        finally:
            # Native work may drain but can never supply a later answer.
            self.stop.set()
            self.begin.set()


class ObjectReader:
    """Share immutable models across encounters, never frames or answers."""

    def __init__(self):
        self._models: ObjectModels | None = None
        self._busy = Lock()

    def available(self) -> bool:
        """Advertise installed detection without loading it. Verify at first use."""
        try:
            return (_ROOT / DETECTOR[0]).is_file()
        except OSError:
            return False

    def _burst(self, watch: FaceWatch, held: bool, request: _Request) -> Observation:
        def check():
            if request.cancelled() or not watch.valid():
                raise Interrupted

        check()
        if self._models is None:
            self._models = ObjectModels()
        if held:
            check()
            self._models.load_pose()
            check()
            request.ready.set()
            request.begin.wait()
        scenes = []
        for _ in range(BURST):
            check()
            scenes.append(self._scene(watch, held, request.cancelled))
        return decide(scenes, held=held)

    def _scene(self, watch, held, cancelled):
        after = monotonic()
        stamp, image, face = watch.next_frame(after, cancelled)

        def fresh():
            if cancelled() or not watch.valid():
                raise Interrupted
            if stamp <= after or not _recent(stamp):
                raise TimeoutError

        fresh()
        scene = self._models.observe(image, face, held, fresh)
        fresh()
        return replace(scene, stamp=stamp)

    def _work(self, watch: FaceWatch, held: bool, request: _Request) -> None:
        try:
            request.answer = self._burst(watch, held, request)
        except Interrupted:
            pass
        except TimeoutError:
            request.answer = _TOO_SLOW
        except (ImportError, OSError, ValueError):
            request.answer = Observation(UNAVAILABLE)
        finally:
            self._busy.release()
            request.done.set()

    def ask(
        self,
        watch: FaceWatch,
        held: bool,
        check_active: Callable[[], None],
        cue: Callable[[], None],
    ) -> Observation:
        """Poll on the voice thread so native inference cannot delay local stop."""
        check_active()
        if watch.owner is None or not watch.valid():
            raise Interrupted
        request = _Request()
        worker = Thread(
            target=self._work,
            args=(watch, held, request),
            name="object-question",
            daemon=True,
        )
        if not self._busy.acquire(blocking=False):
            return _TOO_SLOW
        try:
            worker.start()
        except RuntimeError:
            self._busy.release()
            return Observation(UNAVAILABLE)
        return request.wait(watch, check_active, cue)

    def glance(
        self,
        watch: FaceWatch,
        observation: Observation,
        cancelled: Callable[[], bool],
        update: Callable[[tuple[float, Box]], None],
    ) -> None:
        """Briefly refine one held target without delaying the voice loop."""
        owner = watch.owner
        deadline = monotonic() + _GLANCE_SECONDS

        def stopped():
            return (
                monotonic() >= deadline
                or watch.owner != owner
                or not watch.valid()
                or cancelled()
            )

        if not owner or not observation.grip or not observation.target:
            return
        if self._models is None or not self._busy.acquire(blocking=False):
            return
        try:
            Thread(
                target=self._refine,
                args=(watch, observation, stopped, update),
                name="object-glance",
                daemon=True,
            ).start()
        except RuntimeError:
            self._busy.release()

    def _refine(self, watch, current, stopped, update):
        try:
            for _ in range(_GLANCE_FRAMES):
                if stopped() or not _recent(current.target[0]):
                    return
                scene = self._scene(watch, True, stopped)
                if scene.stamp - current.target[0] >= FRAME_MAX_AGE:
                    return
                current = continue_glance(current, scene)
                if not current or stopped() or not _recent(current.target[0]):
                    return
                update(current.target)
        except (Interrupted, ImportError, OSError, ValueError):
            # Optional refinements stop on the first failure, without a retry.
            return
        finally:
            self._busy.release()
