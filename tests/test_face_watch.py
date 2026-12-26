import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from threading import Event
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch

import numpy as np

from robot_agent import face_watch, pi_camera
from robot_agent.camera import PreviewError
from robot_agent.faces import DIMENSION, SAMPLES, normalize
from robot_agent.interrupt import Interrupted
from robot_agent.objects import Box

_A = normalize([1, 0] + [0] * (DIMENSION - 2))
_B = normalize([0, 1] + [0] * (DIMENSION - 2))
_WEAK = normalize([0.46, 0.89] + [0] * (DIMENSION - 2))


class FaceWatchTests(TestCase):
    def setUp(self):
        self.camera = Mock()
        self.cv = Mock(error=ValueError)
        self.cv.VideoCapture.return_value = self.camera
        self.enterContext(patch.dict(sys.modules, cv2=self.cv))
        self.model = self.enterContext(patch.object(face_watch, "FaceModel"))
        self.enterContext(patch.object(face_watch, "_INTERVAL", 0.003))
        self.enterContext(patch.object(face_watch, "_START_TIMEOUT", 1))
        self.watch = face_watch.FaceWatch(0, {"a": _A, "b": _B})
        self.frame = Mock(size=1, shape=(320, 640, 3))
        self.vector = _A
        self.rows = [[64, 32, 128, 80]]

        def read():
            self.watch._stop.wait(0.002)
            return True, self.frame

        self.camera.read.side_effect = read
        self.model.return_value.observe.side_effect = lambda _: (self.frame, self.rows)
        self.model.return_value.feature.side_effect = lambda *_: self.vector

    def wait_for(self, condition):
        with self.watch._changed:
            self.assertTrue(self.watch._changed.wait_for(condition, 1))

    def test_wake_known_pause_on_bystander_only_resume_same_owner(self):
        with self.watch as current:
            self.assertEqual(current.owner, "a")
            self.assertTrue(current.valid())
            self.assertEqual(current.neck_target()[1], Box(0.1, 0.1, 0.3, 0.35))
            self.rows = [1, 2]
            self.wait_for(lambda: not current.valid())
            self.assertIsNone(current.neck_target())
            self.rows = [[64, 32, 128, 80]]
            self.wait_for(lambda: len(current._recent) == SAMPLES)
            self.assertFalse(current.valid())
            self.assertTrue(current.resume(1))
            self.assertTrue(current.valid())
            self.vector = _B
            self.wait_for(lambda: not current.valid())
            self.assertIsNone(current.neck_target())
            self.assertFalse(current.resume(1))
            self.assertEqual(current.owner, "a")
        self.assertFalse(current.valid())
        self.assertIsNone(current.neck_target())
        self.camera.release.assert_called_once()

    def test_unknown_samples_must_be_fresh_and_lost_consent_cannot_resume(self):
        self.watch = face_watch.FaceWatch(0, {"b": _B})
        with self.watch as current:
            self.assertIsNone(current.owner)
            self.assertIsNone(current.neck_target())
            with self.assertRaises(Interrupted):
                current.next_frame(0, lambda: False)
            start = face_watch.monotonic()
            self.assertEqual(current.samples(), [_A] * SAMPLES)
            self.assertGreaterEqual(current._recent[0][0], start)
            self.vector = _B
            with self.assertRaises(PreviewError):
                current.samples()
            self.assertFalse(current.valid())
            self.assertFalse(current.resume(1))

    def test_consent_binds_the_new_owner_for_revalidation(self):
        self.watch = face_watch.FaceWatch(0, {})
        with self.watch as current:
            current.samples()
            current.bind_enrolled("new", _A)
            self.assertEqual(current.owner, "new")
            self.rows = []
            self.wait_for(lambda: not current.valid())
            self.assertIsNone(current.neck_target())
            self.rows = [[64, 32, 128, 80]]
            self.assertTrue(current.resume(1))

    def test_initial_subject_cannot_leave_a_request_for_the_next_face(self):
        stamp = face_watch.monotonic()
        self.watch._observe(_A, stamp)
        with self.assertRaises(PreviewError):
            self.watch._observe(None, stamp)
        self.assertFalse(self.watch.valid())

    def test_multiple_faces_or_failing_camera_prevent_selection_and_release(self):
        self.rows = [1, 2]
        with self.assertRaises(PreviewError), self.watch:
            self.fail("Ambiguous wake")
        self.model.return_value.feature.assert_not_called()
        self.watch = face_watch.FaceWatch(0, {})
        self.camera.read.side_effect = None
        self.camera.read.return_value = False, None
        with self.assertRaises(PreviewError), self.watch:
            self.fail("Camera unavailable")
        self.assertEqual(self.camera.release.call_count, 2)

    def test_weak_or_competing_match_is_never_a_new_person(self):
        feature = self.model.return_value.feature
        for known in ({"a": _A}, {"a": _A, "b": _A}):
            with self.subTest(known_count=len(known)):
                self.watch = face_watch.FaceWatch(0, known)
                self.vector = _WEAK if len(known) == 1 else _A
                feature.reset_mock()
                with self.assertRaises(PreviewError), self.watch:
                    self.fail("Ambiguous identity")
                self.assertEqual(feature.call_count, 2 * SAMPLES)

    def test_competing_matches_resolve_only_after_a_full_second_window(self):
        tie = normalize([1, 1] + [0] * (DIMENSION - 2))
        first = iter([tie] * SAMPLES)
        feature = self.model.return_value.feature
        feature.side_effect = lambda *_: next(first, _A)
        with self.watch as current:
            self.assertEqual(current.owner, "a")
            self.assertGreaterEqual(feature.call_count, 2 * SAMPLES)

    def test_retry_cannot_fall_back_to_unknown_or_survive_a_change_or_gap(self):
        for vector, delay in ((_B, 0), (_A, 0), (None, 0), (_WEAK, 1)):
            with self.subTest(vector=vector and vector[0], delay=delay):
                watch = face_watch.FaceWatch(0, {"a": _A})
                stamp = face_watch.monotonic()
                for _ in range(SAMPLES):
                    watch._observe(_WEAK, stamp)
                self.assertFalse(watch.valid())
                with (
                    patch.object(face_watch, "monotonic", return_value=stamp + delay),
                    self.assertRaises(PreviewError),
                ):
                    for _ in range(SAMPLES if vector == _B else 1):
                        watch._observe(vector, stamp + delay)
                self.assertFalse(watch.valid())

    def test_stalled_capture_expires_without_a_worker_notification(self):
        unblock = Event()
        with patch.object(face_watch, "FRAME_MAX_AGE", 0.1), self.watch as current:
            try:
                self.camera.read.side_effect = lambda: (unblock.wait(1), self.frame)
                with self.assertRaises(Interrupted):
                    current.next_frame(face_watch.monotonic() + 1, lambda: False)
                self.assertFalse(current.valid())
                self.assertIsNone(current.neck_target())
                self.assertFalse(current.resume(0))
            finally:
                unblock.set()

    def test_object_query_receives_only_fresh_unmirrored_verified_frames(self):
        image = Mock(shape=(320, 640, 3))
        model = self.model.return_value
        model.observe.side_effect = lambda _: (image, [[64, 32, 128, 80]])
        with self.watch as current:
            after = face_watch.monotonic() + 0.01
            for _ in range(2):
                stamp, frame, face = current.next_frame(after, lambda: False)
                self.assertGreater(stamp, after)
                self.assertIs(frame, image)
                self.assertEqual(face, Box(0.1, 0.1, 0.3, 0.35))
                after = stamp
        self.cv.VideoCapture.assert_called_once_with(0)

    def test_one_waiter_only_and_pending_query_ends_on_cancel_or_loss(self):
        started = Event()
        cancel = Event()

        def cancelled():
            started.set()
            return cancel.is_set()

        with self.watch as current, ThreadPoolExecutor(max_workers=1) as pool:
            for lose_face in (False, True):
                started.clear()
                cancel.clear()
                after = face_watch.monotonic() + 1
                pending = pool.submit(current.next_frame, after, cancelled)
                self.assertTrue(started.wait(1))
                with self.assertRaises(Interrupted):
                    current.next_frame(after, lambda: False)
                if lose_face:
                    self.rows = [1, 2]
                else:
                    cancel.set()
                with self.assertRaises(Interrupted):
                    pending.result(timeout=1)
                self.assertEqual(current.valid(), not lose_face)

    def test_missing_model_fails_closed_before_opening_camera(self):
        self.model.side_effect = PreviewError("Model unavailable")
        with self.assertRaises(PreviewError), self.watch:
            self.fail("Missing model")
        self.cv.VideoCapture.assert_not_called()

    def test_pi_camera_serves_one_unmirrored_stream_to_face_and_object_queries(self):
        pi = Mock()
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr[0, 0] = [17, 52, 43]
        request = Mock()
        request.make_array.return_value = bgr
        pi.capture_request.return_value = request
        self.enterContext(
            patch.dict(sys.modules, picamera2=Mock(Picamera2=lambda: nullcontext(pi)))
        )
        pool = self.enterContext(ThreadPoolExecutor(max_workers=1))

        def serve(channel):
            with channel:
                pi_camera._serve(channel)

        def launch(args, *, pass_fds, **kwargs):
            channel = socket.fromfd(pass_fds[0], socket.AF_UNIX, socket.SOCK_STREAM)
            worker = MagicMock()
            worker.__enter__.return_value = worker
            worker.wait.side_effect = pool.submit(serve, channel).result
            return worker

        popen = self.enterContext(patch.object(subprocess, "Popen", side_effect=launch))
        self.watch = face_watch.FaceWatch(face_watch.PICAMERA2, {"a": _A})
        with self.watch as current:
            self.assertEqual(current.owner, "a")
            after, face = current.neck_target()
            stamp, _, box = current.next_frame(after, lambda: False)
            self.assertGreater(stamp, after)
            self.assertEqual(face, box)
            observed = self.model.return_value.observe.call_args.args[0]
            self.assertEqual(observed[0, 0].tolist(), [17, 52, 43])
        self.assertIsNone(current.neck_target())
        pi.create_preview_configuration.assert_called_once_with(
            main={"size": (640, 480), "format": "RGB888"}, queue=False
        )
        pi.capture_request.assert_called_with(flush=True)
        self.assertEqual(pi.capture_request.call_count, request.release.call_count)
        self.cv.VideoCapture.assert_not_called()
        popen.assert_called_once()

    def test_pi_camera_start_failure_reaps_worker_without_fallback(self):
        worker = MagicMock()
        worker.__enter__.return_value = worker
        worker.wait.side_effect = subprocess.TimeoutExpired("camera", 0.3)
        with (
            patch.object(subprocess, "Popen", return_value=worker),
            self.assertRaises(PreviewError),
            face_watch.FaceWatch(face_watch.PICAMERA2, {"a": _A}),
        ):
            self.fail("No camera")
        worker.kill.assert_called_once()
        self.cv.VideoCapture.assert_not_called()

    def test_pi_camera_rejects_interrupted_frame(self):
        parent, child = socket.socketpair()
        with parent, child:
            child.sendall(b"short frame")
            child.shutdown(socket.SHUT_WR)
            with self.assertRaises(OSError):
                pi_camera.read_frame(parent, face_watch.monotonic() + 1)
