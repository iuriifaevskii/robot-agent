from unittest import TestCase

from robot_agent.objects import (
    Box,
    Item,
    Observation,
    Pose,
    Scene,
    continue_glance,
    decide,
)

FACE = Box(0.4, 0.1, 0.6, 0.3)
PHONE = Observation("Схоже, це телефон.", "телефон")
LAPTOP = Item(Box(0.05, 0.6, 0.35, 0.95), "")
CUP = Item(Box(0.78, 0.4, 0.88, 0.55), "чашка")
OTHER_ARM = ((0.82, 0.75), (0.82, 0.57))
STEPS = (0.0, 0.035, 0.07)


def phone(x=0.5):
    return Item(Box(x - 0.04, 0.4, x + 0.04, 0.55), "телефон")


def owner(x=0.5):
    return Pose(FACE.center, (((0.44, 0.78), (x, 0.57)), None))


def held():
    return [Scene(FACE, [phone(0.5 + d)], [owner(0.5 + d)], 10 + d) for d in STEPS]


class PresentedTests(TestCase):
    def test_one_stable_central_item_needs_no_pose(self):
        scenes = [Scene(FACE, [LAPTOP, phone(x)], [], 10.0) for x in (0.5, 0.51, 0.49)]
        self.assertEqual(decide(scenes, held=False), PHONE)
        self.assertIn("зап'ясток", decide(scenes, held=True).reply)

    def test_one_uncertain_frame_blocks_even_two_consistent_frames(self):
        for items in (
            [],
            [CUP],
            [phone(), phone(0.65)],
            [phone(), Item(phone(0.65).box, "")],
            [Item(phone().box, "чашка")],
            [Item(phone().box, "")],
            [Item(Box(0, 0.3, 0.8, 0.6), "телефон")],
            [Item(Box(0.49, 0.49, 0.51, 0.51), "телефон")],
            [Item(Box(0.35, 0.4, 0.65, 0.55), "телефон")],
            [phone(0.65)],
        ):
            with self.subTest(items=items):
                scenes = [Scene(FACE, [phone()], []) for _ in STEPS]
                scenes[1].items[:] = items
                answer = decide(scenes, held=False)
                self.assertIn("по центру", answer.reply)
                self.assertIsNone(answer.label)


class HeldTests(TestCase):
    def test_moving_phone_beats_background_and_another_persons_cup(self):
        scenes = held()
        for index, scene in enumerate(scenes):
            scene.items[:] = [LAPTOP, CUP, *scene.items]
            scene.poses.insert(index % 2, Pose((0.82, 0.3), (None, OTHER_ARM)))
        result = decide(scenes, held=True)
        self.assertEqual(result.label, PHONE.label)
        self.assertEqual(result.target, (10 + STEPS[-1], phone(0.5 + STEPS[-1]).box))
        self.assertEqual(repr(result), repr(PHONE))
        self.assertIn("зап'ясток", decide(scenes[:-1], held=True).reply)

    def test_uncertain_owner_missing_wrist_or_changed_hand_cannot_claim_an_item(self):
        arm = owner().arms[0]
        for poses in (
            [Pose(None, (arm, None))],
            [Pose((0.82, 0.3), (arm, None))],
            [owner(), owner()],
            [owner(), Pose(None, (arm, None))],
            [Pose(FACE.center, (None, None))],
            [Pose(FACE.center, (((0.5, 0.7), (0.5, 1.0)), None))],
            [Pose(FACE.center, (None, arm))],
            [Pose(FACE.center, (arm, arm))],
        ):
            with self.subTest(poses=poses):
                scenes = held()
                scenes[0].poses[:] = poses
                result = decide(scenes, held=True)
                self.assertIn("зап'ясток", result.reply)
                self.assertIsNone(result.target)

    def test_glance_rejects_a_new_hand_class_size_jump_or_drifting_grip(self):
        original = decide(held(), held=True)
        other_hand = Pose(FACE.center, (None, owner(0.57).arms[0]))
        for item, pose in (
            (phone(0.57), other_hand),
            (Item(phone(0.57).box, "чашка"), owner(0.57)),
            (Item(Box(0.47, 0.4, 0.67, 0.55), "телефон"), owner(0.57)),
            (phone(0.8), owner(0.8)),
            (phone(0.62), owner(0.57)),
        ):
            scene = Scene(FACE, [item], [pose], 10.2)
            self.assertIsNone(continue_glance(original, scene))

    def test_two_hands_or_unsupported_cropped_or_conflicting_item(self):
        scenes = held()
        scenes[0].poses[:] = [Pose(FACE.center, (owner().arms[0], OTHER_ARM))]
        for items in (
            [phone(), CUP],
            [Item(phone().box, "")],
            [Item(Box(0.45, 0.4, 0.55, 1), "телефон")],
            [Item(phone().box, "чашка")],
            [CUP],
        ):
            with self.subTest(items=items):
                scenes[0].items[:] = items
                self.assertIn("зап'ясток", decide(scenes, held=True).reply)

    def test_stationary_item_hand_or_different_direction_requires_new_motion(self):
        for hand, item in ((0, 0), (1, 0), (0, 1), (1, -1)):
            scenes = []
            for d in STEPS:
                cup = Item(phone(0.53 + item * d).box, "чашка")
                scenes.append(Scene(FACE, [cup], [owner(0.53 + hand * d)]))
            self.assertIn("посунути", decide(scenes, held=True).reply)

    def test_shift_of_the_whole_scene_is_not_evidence_of_a_grasp(self):
        scenes = []
        for d in STEPS:
            face = Box(0.4 + d, 0.1, 0.6 + d, 0.3)
            pose = Pose(face.center, (((0.44 + d, 0.78), (0.5 + d, 0.57)), None))
            scenes.append(Scene(face, [phone(0.5 + d)], [pose]))
        self.assertIn("посунути", decide(scenes, held=True).reply)
