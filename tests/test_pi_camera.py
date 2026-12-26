"""A real pipe and a simulated rpicam process, without camera hardware."""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from time import monotonic
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from robot_agent import pi_camera
from robot_agent.camera import PreviewError

_FRAME = 640 * 480 * 3 // 2


class PiCameraTests(TestCase):
    def setUp(self):
        reader, writer = os.pipe()
        self.output = self.enterContext(os.fdopen(writer, "wb", buffering=0))
        stream = self.enterContext(os.fdopen(reader, "rb", buffering=0))
        self.process = Mock(stdout=stream)
        self.process.poll.return_value = None
        self.launch = self.enterContext(
            patch.object(subprocess, "Popen", return_value=self.process)
        )
        self.cv = Mock()
        self.enterContext(patch.dict(sys.modules, cv2=self.cv))

    def open_camera(self, **kwargs):
        camera = pi_camera.PiCamera(1, **kwargs)
        self.addCleanup(camera.release)
        return camera

    def read_during(self, camera, send):
        # Synchronize on the consumer without artificial sleeps.
        waiting = Event()
        wait_for = camera._changed.wait_for

        def wait(*args):
            waiting.set()
            return wait_for(*args)

        with (
            patch.object(camera._changed, "wait_for", wait),
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            result = pool.submit(camera.read)
            self.assertTrue(waiting.wait(1))
            send()
            return result.result(timeout=1)

    def test_explicit_camera_streams_complete_i420_frames_without_a_preview(self):
        camera = self.open_camera()
        self.assertTrue(camera.isOpened())
        command = self.launch.call_args.args[0]
        self.assertEqual(command[0], "rpicam-vid")
        for flag, value in (
            ("--camera", "1"),
            ("--width", "640"),
            ("--height", "480"),
            ("--framerate", "10"),
            ("--timeout", "0"),
            ("--codec", "yuv420"),
            ("--output", "-"),
        ):
            self.assertEqual(command[command.index(flag) + 1], value)
        self.assertIn("--nopreview", command)
        self.assertNotIn("--libav-audio", command)
        self.assertEqual(self.launch.call_args.kwargs["stdout"], subprocess.PIPE)
        payload = bytes(range(256)) * (_FRAME // 256)
        sent = []

        def feed():
            self.output.write(payload[:-1])
            self.cv.cvtColor.assert_not_called()
            sent.append(monotonic())
            self.output.write(payload[-1:])

        ok, frame = self.read_during(camera, feed)
        self.assertTrue(ok)
        self.assertIs(frame, self.cv.cvtColor.return_value)
        yuv, conversion = self.cv.cvtColor.call_args.args
        self.assertEqual(yuv.shape, (720, 640))
        self.assertEqual(yuv.dtype, np.uint8)
        self.assertEqual(yuv.tobytes(), payload)
        self.assertIs(conversion, self.cv.COLOR_YUV2BGR_I420)
        self.assertLessEqual(camera.captured_at, sent[0])

    def test_busy_consumer_does_not_queue_or_replay_old_faces(self):
        camera = self.open_camera()
        for value in (1, 2, 3):
            self.output.write(bytes([value]) * _FRAME)
        with camera._changed:
            self.assertTrue(
                camera._changed.wait_for(
                    lambda: camera._latest is not None and camera._latest[1][0] == 3,
                    timeout=1,
                )
            )
        self.cv.cvtColor.assert_not_called()
        ok, _ = self.read_during(camera, lambda: self.output.write(b"f" * _FRAME))
        self.assertTrue(ok)
        self.assertEqual(self.cv.cvtColor.call_args.args[0].tobytes(), b"f" * _FRAME)
        self.output.close()
        self.assertEqual(camera.read(), (False, None))
        self.cv.cvtColor.assert_called_once()

    def test_missing_or_denied_command_does_not_fall_back_to_another_camera(self):
        for failure in (FileNotFoundError, PermissionError):
            self.launch.side_effect = failure
            with self.assertRaisesRegex(PreviewError, "rpicam-vid"):
                pi_camera.PiCamera(1)
        self.cv.VideoCapture.assert_not_called()

    def test_cancelled_or_invalid_request_never_opens_the_device(self):
        stop = Event()
        stop.set()
        with self.assertRaises(PreviewError):
            pi_camera.PiCamera(1, stop=stop)
        with self.assertRaises(PreviewError):
            pi_camera.PiCamera(-1)
        self.launch.assert_not_called()

    def test_partial_frame_and_exit_never_identify_a_face(self):
        camera = self.open_camera()
        self.output.write(b"partial")
        self.output.close()
        self.assertEqual(camera.read(), (False, None))
        self.assertFalse(camera.isOpened())
        self.cv.cvtColor.assert_not_called()
        self.assertTrue(self.process.stdout.closed)

    def test_stalled_start_reaps_a_process_that_ignores_terminate(self):
        self.process.wait.side_effect = [subprocess.TimeoutExpired("camera", 1), 0]
        with patch.object(pi_camera, "_START_SECONDS", 0.05):
            camera = self.open_camera()
            self.assertEqual(camera.read(), (False, None))
        camera.release()
        self.assertFalse(camera.isOpened())
        self.process.terminate.assert_called_once()
        self.process.kill.assert_called_once()
        self.assertEqual(self.process.wait.call_count, 2)
        self.assertFalse(camera._worker.is_alive())

    def test_stalled_stream_after_a_good_frame_fails_instead_of_replaying(self):
        with patch.object(pi_camera, "_FRAME_SECONDS", 0.15):
            camera = self.open_camera()
            ok, _ = self.read_during(camera, lambda: self.output.write(b"x" * _FRAME))
            self.assertTrue(ok)
            self.output.write(b"partial")
            self.assertEqual(camera.read(), (False, None))
        self.cv.cvtColor.assert_called_once()
        self.assertFalse(camera.isOpened())
        self.assertFalse(camera._worker.is_alive())

    def test_face_watch_stop_cancels_a_pending_read_and_closes_the_pipe(self):
        stop = Event()
        camera = self.open_camera(stop=stop)
        self.assertEqual(self.read_during(camera, stop.set), (False, None))
        self.assertFalse(camera._worker.is_alive())
        self.assertTrue(self.process.stdout.closed)
        self.process.wait.assert_called_once()

    def test_thread_start_failure_releases_the_camera(self):
        with (
            patch.object(pi_camera.Thread, "start", side_effect=RuntimeError),
            self.assertRaises(PreviewError),
        ):
            pi_camera.PiCamera(1)
        self.assertTrue(self.process.stdout.closed)
        self.process.wait.assert_called_once()
