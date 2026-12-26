"""Local Ukrainian consent and name readback."""
# ruff: noqa: RUF001

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent.camera import PreviewError
from robot_agent.face_store import FaceVault
from robot_agent.faces import DIMENSION, SAMPLES
from robot_agent.interrupt import Interrupted
from robot_agent.onboarding import FaceQuestions, enroll_by_voice
from robot_agent.storage import StorageError, connect
from robot_agent.voice import SpeechTooLong, TranscriptionError

_VECTOR = (1.0,) + (0.0,) * (DIMENSION - 1)
_YES = ("Так.", "Мене звати Мар'яна.", "так!")


class OnboardingTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.enterContext(closing(connect(root / "agent.sqlite3")))
        self.keys = root / "private"
        key_path = "robot_agent.onboarding.key_directory"
        self.enterContext(patch(key_path, lambda: self.keys))
        self.watch = Mock(owner=None)
        self.watch.valid.return_value = True
        self.watch.samples.return_value = [_VECTOR] * SAMPLES

    def enroll(self, answers=_YES, *, confirmations=True, **kwargs):
        self.ask = Mock(side_effect=answers)
        return enroll_by_voice(
            self.store,
            self.watch,
            FaceQuestions(self.ask, confirmations),
            expected=self.store.face_references(),
            **kwargs,
        )

    def assert_no_enrollment(self):
        self.assertEqual(self.store.list_users(), [])
        self.assertEqual(self.store.face_references(), [])

    def test_direct_setup_ignores_a_greeting_and_retries_only_the_name(self):
        user = self.enroll(("Привіт!", "Мене звати Юрій."), confirmations=False)
        self.assertEqual(user.display_name, "Юрій")
        first, retry = [call.args[0] for call in self.ask.call_args_list]
        self.assertIn("зашифрований шаблон обличчя", first)
        self.assertNotIn("шаблон", retry)
        self.assertIn("ім'я", retry)

    def test_readback_creates_only_a_new_encrypted_profile(self):
        existing = self.store.create_user("Мар'яна")
        user = self.enroll()
        self.assertNotEqual(existing, user.user_id)
        self.assertEqual(user.display_name, "Мар'яна")
        self.assertEqual(self.ask.call_count, 3)
        self.assertIn(user.display_name, self.ask.call_args.args[0])
        self.assertEqual(self.store.list_sessions(user.user_id), [])
        (row,) = self.store.face_references()
        self.assertEqual(row[0], user.user_id)
        self.assertEqual(FaceVault(self.keys).open(*row), _VECTOR)
        with self.assertRaises(PreviewError):
            self.enroll(("Yes", "Anna-Maria", "yes"))
        self.assertEqual(len(self.store.list_users()), 2)
        self.assertEqual(self.store.face_references(), [row])

    def test_each_step_can_recover_once_and_repeats_the_correct_name(self):
        user = self.enroll(
            (
                "",
                "Так, погоджуюся.",
                "Юра К.",
                "Мене звати Юрій.",
                "Так?",
                "Підтверджую!",
            )
        )
        prompts = [call.args[0] for call in self.ask.call_args_list]
        self.assertEqual(len(prompts), 6)
        self.assertIn("Стоп, стоп, стоп", prompts[1])
        self.assertIn("Юрій", prompts[4])
        self.assertIn("Юрій", prompts[5])
        self.assertNotEqual(prompts[4], prompts[5])
        self.assertEqual(self.store.list_users(), [(user.user_id, "Юрій")])
        self.assertEqual(len(self.store.face_references()), 1)
        self.watch.samples.assert_called_once_with()

    def test_local_speech_errors_allow_fresh_answers(self):
        user = self.enroll(
            (
                TranscriptionError(),
                "Погоджуюсь!",
                "Юра",
                SpeechTooLong(),
                "Так, підтверджую.",
            )
        )
        self.assertEqual(self.ask.call_count, 5)
        self.assertEqual(user.display_name, "Юра")
        self.watch.samples.assert_called_once_with()

    def test_no_samples_without_both_confirmations_and_a_valid_name(self):
        cases = (
            ("Ні",),
            ("Стоп, стоп, стоп!",),
            ("Так?", "Так?"),
            ("так, але не зараз",),
            ("Так, не погоджуюся.",),
            ("Робот, так", "Робот, так"),
            ("", ""),
            (TranscriptionError(), SpeechTooLong()),
            ("так", "Стоп"),
            ("так", "Зупинись!"),
            ("так", "/user use test", "A" * 65),
            ("так", "Погоджуюсь!", "Підтверджую."),
            ("так", "Погоджуюся", "Так"),
            ("так", "Юра", "Ні, Юрій"),
            ("так", "Юра", "", "Скасуй"),
            ("так", "Юра", "", ""),
        )
        for answers in cases:
            with self.subTest(answers=answers):
                with self.assertRaises(PreviewError):
                    self.enroll(answers)
                self.assertEqual(self.ask.call_count, len(answers))
        self.watch.samples.assert_not_called()
        self.assertFalse(self.keys.exists())
        self.assert_no_enrollment()

    def test_lost_face_during_transcription_prevents_a_retry(self):
        def leave(prompt):
            self.watch.valid.return_value = False
            raise TranscriptionError

        with self.assertRaises(PreviewError):
            self.enroll(leave)
        self.assertEqual(self.ask.call_count, 1)
        self.watch.samples.assert_not_called()
        self.assert_no_enrollment()

    def test_interrupted_prompt_and_lost_subject_do_not_enroll(self):
        with self.assertRaises(Interrupted):
            self.enroll(("так", "Юра", Interrupted()))

        def leave(prompt):
            self.watch.valid.return_value = False
            return "так"

        with self.assertRaises(PreviewError):
            self.enroll(leave)
        self.assertEqual(self.ask.call_count, 1)
        self.watch.samples.assert_not_called()
        self.watch.valid.return_value = True
        self.watch.samples.side_effect = PreviewError("Lost face")
        with self.assertRaises(PreviewError):
            self.enroll()
        self.assert_no_enrollment()

    def test_cancel_during_encryption_rolls_back_both_rows(self):
        cancelled = Mock(return_value=False)

        def interrupt(owner, vector):
            cancelled.return_value = True
            return b"unused"

        with (
            patch.object(FaceVault, "seal", side_effect=interrupt),
            self.assertRaises(PreviewError),
        ):
            self.enroll(cancelled=cancelled)
        self.assert_no_enrollment()

    def test_loss_between_insert_and_commit_saves_neither_profile_nor_face(self):
        self.store.check_access = Mock(side_effect=[None, Interrupted()])
        with self.assertRaises(Interrupted):
            self.enroll()
        self.assert_no_enrollment()

    def test_changed_snapshot_since_wake_cannot_create_a_profile(self):
        user = self.enroll()
        with self.assertRaises(StorageError):
            questions = FaceQuestions(Mock(side_effect=_YES), confirmations=True)
            enroll_by_voice(self.store, self.watch, questions, expected=[])
        self.assertEqual(self.store.list_users(), [(user.user_id, user.display_name)])
