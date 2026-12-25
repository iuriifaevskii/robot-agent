from unittest import TestCase

from robot_agent.tracking import FaceTracker

TARGET = (10, 10, 100, 100)
OTHER = (250, 10, 100, 100)


class TrackingTests(TestCase):
    def setUp(self):
        self.tracker = FaceTracker()

    def acquire(self):
        for now in (0.0, 0.1):
            self.tracker.update([TARGET], now)
            self.assertIsNone(self.tracker.focus_id)
        visible = self.tracker.update([TARGET], 0.2)
        self.assertEqual(visible, {self.tracker.focus_id: TARGET})
        return self.tracker.focus_id

    def test_empty_scene_and_multiple_faces_have_no_initial_focus(self):
        self.assertEqual(self.tracker.update([], 0), {})
        self.assertEqual(self.tracker.status, "IDLE")
        for now in (0.1, 0.2, 0.3, 0.4):
            self.tracker.update([TARGET, OTHER], now)
            self.assertIsNone(self.tracker.focus_id)
        self.assertEqual(self.tracker.status, "MULTIPLE")

    def test_motion_bystander_reordering_and_short_miss(self):
        focus = self.acquire()
        moved = (22, 14, 104, 104)
        visible = self.tracker.update([OTHER, moved], 0.3)
        self.assertEqual(len(visible), 2)
        self.assertEqual(visible[focus], moved)
        self.assertEqual(self.tracker.update([moved, OTHER], 0.4), visible)
        self.assertNotIn(focus, self.tracker.update([OTHER], 0.5))
        self.assertEqual(self.tracker.status, "MISSING")
        self.assertEqual(self.tracker.update([OTHER, moved], 0.9), visible)
        self.assertEqual(self.tracker.focus_id, focus)

    def test_expiry_requires_reset_or_empty_scene_before_new_focus(self):
        focus = self.acquire()
        self.tracker.update([TARGET, OTHER], 0.3)
        for now in (1.1, 1.2, 1.3, 1.4):
            self.tracker.update([OTHER], now)
            self.assertIsNone(self.tracker.focus_id)
        self.assertEqual(self.tracker.status, "LOST")
        self.tracker.update([], 2.3)
        for now in (2.4, 2.5, 2.6):
            self.tracker.update([OTHER], now)
        self.assertIsNotNone(self.tracker.focus_id)
        self.assertNotEqual(self.tracker.focus_id, focus)

    def test_two_candidates_for_focus_require_reset(self):
        focus = self.acquire()
        self.tracker.update([TARGET, (45, 10, 100, 100)], 0.3)
        for now in (0.4, 0.5, 0.6):
            self.tracker.update([TARGET], now)
            self.assertIsNone(self.tracker.focus_id)
        self.assertEqual(self.tracker.status, "UNCERTAIN")
        self.tracker.reset()
        self.assertNotEqual(self.acquire(), focus)

    def test_merged_box_cannot_inherit_focus(self):
        self.acquire()
        self.tracker.update([TARGET, (120, 10, 100, 100)], 0.3)
        self.tracker.update([(60, 10, 100, 100)], 0.4)
        self.assertIsNone(self.tracker.focus_id)
        self.assertEqual(self.tracker.status, "UNCERTAIN")
