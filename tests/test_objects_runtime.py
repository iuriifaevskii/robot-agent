"""No physical camera, provider, model files or ONNX dependency."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent import objects_runtime as runtime
from robot_agent.interrupt import Interrupted
from robot_agent.objects import BURST, Box, Item, Observation, Pose, Scene, decide

_FACE = Box(0.4, 0.1, 0.6, 0.3)
_SCENE = Scene(_FACE, [Item(Box(0.4, 0.4, 0.6, 0.6), "чашка")], [])


def _held(x):
    cup = Item(Box(x - 0.05, 0.4, x + 0.05, 0.55), "чашка")
    person = Pose(_FACE.center, (((0.4, 0.75), (x, 0.57)), None))
    return Scene(_FACE, [cup], [person])


class ObjectReaderTests(TestCase):
    def setUp(self):
        self.watch = Mock(owner="owner")
        self.watch.next_frame.side_effect = lambda *_: (
            runtime.monotonic(),
            object(),
            _FACE,
        )
        self.reader = runtime.ObjectReader()
        self.factory = self.enterContext(patch.object(runtime, "ObjectModels"))
        self.models = self.factory.return_value
        self.models.observe.return_value = _SCENE
        self.cue = Mock()
        self.check = Mock()

    def ask(self, held=False):
        return self.reader.ask(self.watch, held, self.check, self.cue)

    def test_advertise_only_an_installed_detector_without_loading_it(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(runtime, "_ROOT", root))
        self.assertFalse(self.reader.available())
        (root / runtime.DETECTOR[0]).touch()
        self.assertTrue(self.reader.available())
        self.factory.assert_not_called()
        self.watch.next_frame.assert_not_called()

    def test_each_request_collects_new_frames_and_loads_only_required_models(self):
        self.factory.assert_not_called()
        self.assertEqual(self.ask(), Observation("Схоже, це чашка.", "чашка"))
        self.models.load_pose.assert_not_called()
        self.cue.assert_not_called()
        thread = get_ident()

        def prompt():
            self.assertEqual(thread, get_ident())
            self.models.load_pose.assert_called_once()
            self.assertEqual(self.watch.next_frame.call_count, BURST)

        self.cue.side_effect = prompt
        uncertain = self.ask(held=True)
        self.assertIn("зап'ясток", uncertain.reply)
        self.assertIsNone(uncertain.label)
        self.cue.assert_called_once()
        self.factory.assert_called_once()
        self.assertEqual(self.models.observe.call_count, BURST * 2)

    def test_failures_and_unavailable_pose_do_not_block_presentations(self):
        self.models.load_pose.side_effect = FileNotFoundError("private")
        self.assertEqual(self.ask(held=True), Observation(runtime.UNAVAILABLE))
        self.watch.next_frame.assert_not_called()
        self.cue.assert_not_called()
        self.assertEqual(self.ask().label, "чашка")
        self.models.observe.side_effect = ValueError("invalid tensor")
        self.assertEqual(self.ask(), Observation(runtime.UNAVAILABLE))

    def test_unknown_lost_or_interrupted_cannot_query(self):
        self.watch.owner = None
        with self.assertRaises(Interrupted):
            self.ask()
        self.factory.assert_not_called()
        self.watch.owner = "owner"
        self.cue.side_effect = Interrupted
        with self.assertRaises(Interrupted):
            self.ask(held=True)
        self.watch.next_frame.assert_not_called()

    def test_stop_does_not_wait_for_blocked_inference_or_queue_more(self):
        running, release = Event(), Event()
        self.addCleanup(release.set)

        def blocked(*_):
            running.set()
            release.wait(2)
            return _SCENE

        def stop():
            if running.is_set():
                raise Interrupted

        self.check.side_effect = stop
        self.models.observe.side_effect = blocked
        with self.assertRaises(Interrupted):
            self.ask()
        self.check.side_effect = None
        self.assertEqual(self.ask(), runtime._TOO_SLOW)
        self.models.observe.assert_called_once()
        release.set()
        self.assertTrue(self.reader._busy.acquire(timeout=1))
        self.reader._busy.release()
        self.models.observe.side_effect = None
        self.models.observe.return_value = Scene(_FACE, [], [])
        self.assertIn("по центру", self.ask().reply)
        self.assertEqual(self.watch.next_frame.call_count, BURST + 1)

    def test_no_stale_result_after_identity_loss_timeout_or_frame_expiry(self):
        def leave(*_):
            self.watch.valid.return_value = False
            return _SCENE

        self.models.observe.side_effect = leave
        with self.assertRaises(Interrupted):
            self.ask()
        self.watch.valid.return_value = True
        self.models.observe.reset_mock(side_effect=True)
        self.watch.next_frame.side_effect = lambda after, _: (after, object(), _FACE)
        self.assertEqual(self.ask(), runtime._TOO_SLOW)
        self.models.observe.assert_not_called()
        with patch.object(runtime, "_TIMEOUT", 0):
            self.assertEqual(self.ask(), runtime._TOO_SLOW)
        self.models.observe.assert_not_called()

    def test_frame_expiring_during_detection_never_runs_pose(self):
        clock = self.enterContext(patch.object(runtime, "monotonic", return_value=1.0))

        def frame(*_):
            clock.return_value += 0.01
            return clock(), object(), _FACE

        def detect(_image, _face, _held, check):
            clock.return_value += runtime.FRAME_MAX_AGE
            check()
            return _SCENE

        self.watch.next_frame.side_effect = frame
        self.models.observe.side_effect = detect
        result = self.ask(held=True)
        self.assertEqual(result, runtime._TOO_SLOW)
        self.assertIsNone(result.label)
        self.models.observe.assert_called_once()

    def test_held_target_uses_capture_time_and_expires_before_delivery(self):
        clock = self.enterContext(patch.object(runtime, "monotonic", return_value=1.0))
        captured = []

        def frame(*_):
            clock.return_value += 0.125
            scene = _held(0.4 + 0.05 * (len(captured) % BURST))
            captured.append((clock(), scene.items[0].box))
            return clock(), scene, _FACE

        def detect(scene, *_):
            clock.return_value += 0.125
            return scene

        def delayed(scenes, *, held):
            clock.return_value += runtime.FRAME_MAX_AGE
            return decide(scenes, held=held)

        self.watch.next_frame.side_effect = frame
        self.models.observe.side_effect = detect
        result = self.ask(held=True)
        self.assertEqual(result.target, captured[-1])
        with patch.object(runtime, "decide", delayed):
            self.assertEqual(self.ask(held=True), runtime._TOO_SLOW)

    def _observe_hand(self):
        self.models.observe.side_effect = [_held(x) for x in (0.4, 0.45, 0.5)]
        return self.ask(held=True)

    def _wait_for_glance(self):
        self.assertTrue(self.reader._busy.acquire(timeout=1))
        self.reader._busy.release()

    def test_glance_is_bounded_and_never_reacquires_after_ambiguity(self):
        initial = self._observe_hand()
        scenes = [_held(x) for x in (0.52, 0.53, 0.57, 0.55, 0.56)]
        for expected in (4, 1):
            if expected == 1:
                scenes[1].items.append(scenes[1].items[0])
            self.models.observe.side_effect = scenes
            updates = []
            self.reader.glance(self.watch, initial, lambda: False, updates.append)
            self._wait_for_glance()
            self.assertEqual(
                [box for _, box in updates],
                [scene.items[0].box for scene in scenes[:expected]],
            )

    def test_glance_drops_a_late_result_after_cancellation_or_owner_change(self):
        initial = self._observe_hand()
        cancel = Event()
        update = Mock()

        def changed():
            self.watch.owner = "changed"

        for interrupt in (cancel.set, changed):
            cancel.clear()

            def detect(*_, interrupt=interrupt):
                interrupt()
                return _held(0.52)

            self.models.observe.side_effect = detect
            self.reader.glance(self.watch, initial, cancel.is_set, update)
            self._wait_for_glance()
            update.assert_not_called()

    def test_corrupt_model_cannot_be_opened(self):
        with TemporaryDirectory() as folder:
            name, expected = runtime.DETECTOR
            path = Path(folder) / name
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                runtime.verified_bytes(path, expected)
