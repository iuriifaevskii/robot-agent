"""No physical camera, provider, model files or ONNX dependency."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, get_ident
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent import objects_runtime as runtime
from robot_agent.interrupt import Interrupted
from robot_agent.objects import BURST, Box, Item, Scene

_FACE = Box(0.4, 0.1, 0.6, 0.3)
_SCENE = Scene(_FACE, [Item(Box(0.4, 0.4, 0.6, 0.6), "чашка")], [])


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

    def test_each_request_collects_new_frames_and_loads_only_required_models(self):
        self.factory.assert_not_called()
        self.assertEqual(self.ask(), "Схоже, це чашка.")
        self.models.load_pose.assert_not_called()
        self.cue.assert_not_called()
        thread = get_ident()

        def prompt():
            self.assertEqual(thread, get_ident())
            self.models.load_pose.assert_called_once()
            self.assertEqual(self.watch.next_frame.call_count, BURST)

        self.cue.side_effect = prompt
        self.assertIn("зап'ясток", self.ask(held=True))
        self.cue.assert_called_once()
        self.factory.assert_called_once()
        self.assertEqual(self.models.observe.call_count, BURST * 2)

    def test_failures_and_unavailable_pose_do_not_block_presentations(self):
        self.models.load_pose.side_effect = FileNotFoundError("private")
        self.assertEqual(self.ask(held=True), runtime.UNAVAILABLE)
        self.watch.next_frame.assert_not_called()
        self.cue.assert_not_called()
        self.assertIn("чашка", self.ask())
        self.models.observe.side_effect = ValueError("invalid tensor")
        self.assertEqual(self.ask(), runtime.UNAVAILABLE)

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
        self.assertIn("по центру", self.ask())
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
        self.assertEqual(self.ask(held=True), runtime._TOO_SLOW)
        self.models.observe.assert_called_once()

    def test_corrupt_model_cannot_be_opened(self):
        with TemporaryDirectory() as folder:
            name, expected = runtime.DETECTOR
            path = Path(folder) / name
            path.write_bytes(b"broken")
            with self.assertRaises(ValueError):
                runtime.verified_bytes(path, expected)
