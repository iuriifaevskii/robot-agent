"""Bounded CPU inference on demand. The caller retains all session access."""

import hashlib
from collections.abc import Callable
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

from robot_agent.face_watch import FRAME_MAX_AGE, FaceWatch
from robot_agent.interrupt import Interrupted
from robot_agent.objects import BURST, Box, Scene, decide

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
_TOO_SLOW = "Не встиг роздивитися предмет. Запитай ще раз."
_TIMEOUT = 3.5
_POLL = 0.02


def _load(root: Path, model: tuple[str, str]):
    import onnxruntime as ort

    name, expected = model
    data = (root / name).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Unexpected YOLO model checksum.")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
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

    def observe(
        self, image, face: Box, held: bool, check: Callable[[], None]
    ) -> Scene:
        import cv2

        from robot_agent.yolo import decode_items, decode_poses, preprocess

        tensor, transform = preprocess(cv2, image)
        inputs = {"images": tensor}
        check()
        items = decode_items(self.detector.run(["output0"], inputs)[0], transform)
        poses = []
        if held:
            check()
            poses = decode_poses(self.pose.run(["output0"], inputs)[0], transform)
        return Scene(face, items, poses)


class ObjectReader:
    """Share immutable models across encounters, never frames or answers."""

    def __init__(self):
        self._models: ObjectModels | None = None
        self._busy = Lock()

    def _burst(self, watch: FaceWatch, held: bool, cancelled: Callable[[], bool]):
        def check():
            if cancelled() or not watch.valid():
                raise Interrupted

        check()
        if self._models is None:
            self._models = ObjectModels()
        if held:
            check()
            self._models.load_pose()
        scenes = []
        for _ in range(BURST):
            check()
            after = monotonic()
            stamp, image, face = watch.next_frame(after, cancelled)
            if stamp <= after or monotonic() - stamp >= FRAME_MAX_AGE:
                return _TOO_SLOW
            scenes.append(self._models.observe(image, face, held, check))
            del image
            check()
            if monotonic() - stamp >= FRAME_MAX_AGE:
                return _TOO_SLOW
        return decide(scenes, held=held)

    def ask(
        self, watch: FaceWatch, held: bool, check_active: Callable[[], None]
    ) -> str:
        """Poll on the voice thread so native inference cannot delay local stop."""
        check_active()
        if watch.owner is None or not watch.valid():
            raise Interrupted
        stop, done = Event(), Event()
        deadline = monotonic() + _TIMEOUT
        answer = None

        def cancelled():
            return stop.is_set() or monotonic() >= deadline

        def work():
            nonlocal answer
            try:
                answer = self._burst(watch, held, cancelled)
            except Interrupted:
                pass
            except Exception:
                # OpenCV and ONNX Runtime wheels expose different native errors.
                # Do not relay paths, tensors or runtime diagnostics to voice.
                answer = UNAVAILABLE
            finally:
                self._busy.release()
                done.set()

        if not self._busy.acquire(blocking=False):
            return _TOO_SLOW
        try:
            Thread(target=work, name="object-question", daemon=True).start()
        except RuntimeError:
            self._busy.release()
            return UNAVAILABLE
        try:
            while not done.wait(_POLL) and not cancelled():
                check_active()
            check_active()
            if not watch.valid():
                raise Interrupted
            if cancelled():
                return _TOO_SLOW
            if answer is None:
                raise Interrupted
            return answer
        finally:
            # A late native call can drain, but cannot publish or start a new run.
            stop.set()
