from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent.camera import PreviewError
from robot_agent.face_capture import capture
from robot_agent.faces import DIMENSION, SAMPLES

_ROW = [20, 40, 100, 100]
_VECTOR = (1.0,) + (0.0,) * (DIMENSION - 1)


class FaceCaptureTests(TestCase):
    def setUp(self):
        self.cv = Mock()
        self.cv.VideoCapture.return_value.read.return_value = True, Mock()
        self.cv.getWindowProperty.return_value = 1
        self.cv.flip.return_value.shape = (360, 640, 3)
        self.model = self.enterContext(patch("robot_agent.face_capture.FaceModel"))
        self.model.return_value.observe.return_value = Mock(), [_ROW]
        self.model.return_value.feature.return_value = _VECTOR
        self.cv.waitKey.return_value = 32
        self.clock = 0

        def tick():
            self.clock += 0.08
            return self.clock

        self.enterContext(patch("robot_agent.face_capture.time.monotonic", tick))

    def test_enrollment_waits_for_key_and_single_stable_face(self):
        self.cv.waitKey.side_effect = [-1] * 5 + [32] + [-1] * 5
        self.assertEqual(capture(self.cv, 0, enroll=True), [_VECTOR] * SAMPLES)
        self.assertEqual(self.cv.imshow.call_count, 10)
        self.cv.VideoCapture.return_value.release.assert_called_once()
        self.cv.destroyAllWindows.assert_called_once()

    def test_cancel_before_confirmation_keeps_no_samples(self):
        self.cv.waitKey.side_effect = [-1, -1, -1, 27]
        with self.assertRaisesRegex(PreviewError, "cancelled"):
            capture(self.cv, 0, enroll=True)
        self.model.return_value.feature.assert_not_called()

    def test_bystander_missing_face_and_track_change_abort_collection(self):
        for rows in ([_ROW, _ROW], [], [[305, 30, 100, 100]]):
            with self.subTest(rows=rows):
                self.model.return_value.observe.side_effect = [
                    *[(Mock(), [_ROW])] * 3,
                    (Mock(), rows),
                ]
                with self.assertRaises(PreviewError):
                    capture(self.cv, 1, enroll=True)

    def test_no_face_timeout_and_low_quality_never_return_a_match(self):
        self.model.return_value.feature.return_value = None
        with self.assertRaisesRegex(PreviewError, "Move closer"):
            capture(self.cv, 0, enroll=False)
        self.model.return_value.observe.return_value = Mock(), []
        with self.assertRaisesRegex(PreviewError, "timed out"):
            capture(self.cv, 0, enroll=False)

    def test_timeout_or_escape_during_last_inference_discards_samples(self):
        def slow_feature(image, row):
            if self.model.return_value.feature.call_count == SAMPLES:
                self.clock += 31
            return _VECTOR

        self.model.return_value.feature.side_effect = slow_feature
        with self.assertRaisesRegex(PreviewError, "timed out"):
            capture(self.cv, 0, enroll=True)
        self.model.return_value.feature.side_effect = None
        self.cv.waitKey.side_effect = [32] * (2 + SAMPLES) + [27]
        with self.assertRaisesRegex(PreviewError, "cancelled"):
            capture(self.cv, 0, enroll=True)
