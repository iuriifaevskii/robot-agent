from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from robot_agent.objects import Box, Item, Pose
from robot_agent.yolo import Transform, decode_items, decode_poses, preprocess


class YoloTests(TestCase):
    def test_rgb_letterbox_uses_rounded_resize_without_mirroring(self):
        frame = np.zeros((722, 1280, 3), dtype=np.uint8)
        resized = np.zeros((361, 640, 3), dtype=np.uint8)
        resized[0, 0] = [255, 100, 0]
        cv = Mock()
        cv.resize.return_value = resized
        tensor, transform = preprocess(cv, frame)
        cv.resize.assert_called_once_with(frame, (640, 361))
        self.assertEqual(tensor.shape, (1, 3, 640, 640))
        self.assertEqual(tensor.dtype, np.float32)
        self.assertTrue(tensor.flags.c_contiguous)
        np.testing.assert_allclose(tensor[0, :, 139, 0], [0, 100 / 255, 1])
        np.testing.assert_allclose(tensor[0, :, 138, 0], 114 / 255)
        np.testing.assert_allclose(tensor[0, :, 500, 0], 114 / 255)
        self.assertEqual(transform.point(160, 319.5), (0.25, 0.5))

    def test_suppress_same_class_only_preserving_other_plausible_items(self):
        output = np.zeros((1, 84, 8400), dtype=np.float32)
        for i, (category, confidence) in enumerate(
            [(67, 0.8), (67, 0.9), (41, 0.7), (0, 0.99), (63, 0.6), (39, 0.1)]
        ):
            output[0, :4, i] = [240, 320, 80, 160]
            output[0, 4 + category, i] = confidence
        output[0, 0, 0] += 1
        box = Box(0.125, 0.375, 0.375, 0.625)
        self.assertEqual(
            decode_items(output, Transform(320, 640, 160, 0)),
            [Item(box, "телефон"), Item(box, "чашка"), Item(box, "")],
        )

    def test_cropped_item_cannot_supply_label_and_padding_is_ignored(self):
        output = np.zeros((1, 84, 8400), dtype=np.float32)
        output[0, :4, 0] = [320, 160, 160, 160]
        output[0, :4, 1] = [320, 40, 160, 40]
        output[0, 4 + 39, :2] = 0.9
        self.assertEqual(
            decode_items(output, Transform(640, 320, 0, 160)),
            [Item(Box(0.375, 0, 0.625, 0.25), "")],
        )

    def test_one_box_with_competing_cup_and_bottle_scores_is_ambiguous(self):
        output = np.zeros((1, 84, 8400), dtype=np.float32)
        output[0, :4, 0] = [320, 320, 160, 160]
        output[0, 4 + 39, 0] = 0.72
        output[0, 4 + 41, 0] = 0.70
        self.assertEqual(
            decode_items(output, Transform(640, 640, 0, 0)),
            [Item(Box(0.375, 0.375, 0.625, 0.625), "")],
        )

    def test_face_and_wrists_stay_on_their_original_sides(self):
        output = np.zeros((1, 56, 8400), dtype=np.float32)
        output[0, :5, 0] = [320, 320, 480, 320, 0.91]
        points = output[0, 5:, 0].reshape(17, 3)
        points[0] = [320, 240, 0.99]
        points[7:11] = [
            [480, 400, 0.8],
            [160, 400, 0.8],
            [400, 320, 0.9],
            [240, 320, 0.9],
        ]
        transform = Transform(640, 320, 0, 160)
        left = ((0.75, 0.75), (0.625, 0.5))
        right = ((0.25, 0.75), (0.375, 0.5))
        self.assertEqual(
            decode_poses(output, transform), [Pose((0.5, 0.25), (left, right))]
        )
        points[0, 2] = 0.1
        points[9, 1] = 150
        points[8, 2] = 0.2
        self.assertEqual(decode_poses(output, transform), [Pose(None, (None, None))])

    def test_reject_invalid_tensor_without_guessing_a_label(self):
        transform = Transform(640, 640, 0, 0)
        output = np.zeros((1, 84, 8400), dtype=np.float32)
        self.assertEqual(decode_items(output, transform), [])
        with self.assertRaises(ValueError):
            decode_poses(output, transform)
        for bad in [np.nan, np.inf, 1.25, -1]:
            output[0, 4, 0] = bad
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                decode_items(output, transform)
