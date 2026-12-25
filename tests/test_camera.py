from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent import camera


class OpenCVError(Exception):
    pass


class CameraTests(TestCase):
    def setUp(self):
        self.cv = Mock(error=OpenCVError)
        self.capture = self.cv.VideoCapture.return_value
        self.capture.read.return_value = True, Mock(shape=(720, 1280, 3))
        self.cv.flip.return_value = Mock(shape=(360, 640, 3))
        self.cv.copyMakeBorder.return_value = Mock(shape=(424, 640, 3))
        self.cv.waitKey.return_value = ord("q")
        self.cv.getWindowProperty.return_value = 1
        self.detector = Mock()
        self.detector.detect.return_value = 1, None
        self.errors = StringIO()
        self.enterContext(redirect_stderr(self.errors))
        self.enterContext(patch.dict("sys.modules", cv2=self.cv))

    def preview(self):
        with patch.object(camera, "load_detector", return_value=self.detector):
            return camera.main(["--camera", "2"])

    def assert_closed(self):
        self.capture.release.assert_called_once_with()
        self.cv.destroyAllWindows.assert_called_once_with()

    def test_missing_library_and_negative_index(self):
        with patch.dict("sys.modules", cv2=None):
            self.assertEqual(camera.main([]), 1)
        self.assertIn("setup-camera.sh", self.errors.getvalue())
        with self.assertRaises(SystemExit) as error:
            camera.main(["--camera", "-1"])
        self.assertEqual(error.exception.code, 2)
        self.cv.VideoCapture.assert_not_called()

    def test_missing_or_corrupt_model_never_opens_camera(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.onnx"
            with self.assertRaisesRegex(camera.PreviewError, "setup-camera"):
                camera.load_detector(self.cv, path)
            path.write_bytes(b"incomplete download")
            with self.assertRaisesRegex(camera.PreviewError, "checksum"):
                camera.load_detector(self.cv, path)
        self.cv.FaceDetectorYN.create.assert_not_called()
        self.cv.VideoCapture.assert_not_called()

    def test_bounded_preview_with_focus_reset_and_skipped_frame(self):
        self.cv.waitKey.side_effect = [-1, -1, -1, ord("r"), ord("q")]
        self.detector.detect.return_value = 1, [[30.8, 42.3, 90, 95, 0.98]]
        times = [0.0, 0.01, 0.1, 0.2, 0.3]
        with patch.object(camera.time, "monotonic", side_effect=times):
            self.assertEqual(self.preview(), 0)
        self.cv.VideoCapture.assert_called_once_with(2)
        self.assertEqual(self.capture.read.call_count, 5)
        self.assertEqual(self.cv.imshow.call_count, 4)
        self.detector.setInputSize.assert_called_with((640, 360))
        labels = [call.args[1] for call in self.cv.putText.call_args_list]
        self.assertIn("TRACKING   |   Faces 1   |   10.0 FPS", labels)
        self.assertIn("#2", labels)
        colors = [call.args[3] for call in self.cv.rectangle.call_args_list]
        self.assertEqual(colors[0], colors[-1])
        self.assertNotEqual(colors[0], colors[2])
        self.assert_closed()

    def test_empty_frame_without_faces_and_normal_exit_paths(self):
        for key, visible in [(27, 1), (ord("Q"), 1), (-1, 0)]:
            with self.subTest(key=key):
                self.cv.reset_mock()
                self.cv.waitKey.return_value = key
                self.cv.getWindowProperty.return_value = visible
                self.assertEqual(self.preview(), 0)
                self.cv.rectangle.assert_not_called()
                self.assert_closed()

    def test_denied_camera_is_released_with_permission_hint(self):
        self.capture.isOpened.return_value = False
        self.assertEqual(self.preview(), 1)
        self.assertIn("Privacy & Security", self.errors.getvalue())
        self.capture.release.assert_called_once_with()
        self.capture.read.assert_not_called()

    def test_failed_read_and_keyboard_interrupt_release_camera(self):
        self.capture.read.return_value = False, None
        self.assertEqual(self.preview(), 1)
        self.assertIn("frame unavailable", self.errors.getvalue())
        self.assert_closed()
        self.cv.reset_mock()
        self.capture.read.side_effect = KeyboardInterrupt
        self.assertEqual(self.preview(), 0)
        self.assert_closed()

    def test_detector_or_display_failure_releases_camera(self):
        for operation in (self.detector.detect, self.cv.imshow):
            with self.subTest(operation=operation):
                self.cv.reset_mock()
                operation.side_effect = OpenCVError("failed")
                self.assertEqual(self.preview(), 1)
                self.assertIn("OpenCV preview failed", self.errors.getvalue())
                self.assert_closed()
                operation.side_effect = None
