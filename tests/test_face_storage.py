"""Atomic profile ownership and removal with dummy sealed face payloads."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from robot_agent.identity import resolve_user
from robot_agent.storage import StorageError, connect


class FaceStorageTests(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "agent.sqlite3"
        self.store = self.open_store()

    def open_store(self):
        return self.enterContext(closing(connect(self.path)))

    def test_same_name_creates_distinct_profiles_without_sessions(self):
        def enroll():
            return self.store.enroll_face(
                user_id=None,
                display_name="Юра",
                pipeline="model-v1",
                seal=lambda owner: owner.encode(),
                expected=self.store.face_references(),
            )

        first, second = enroll(), enroll()
        self.assertNotEqual(first, second)
        self.store.close()
        reopened = self.open_store()
        self.assertEqual(reopened.list_users(), [(first, "Юра"), (second, "Юра")])
        owners = sorted([first, second])
        self.assertEqual(
            reopened.face_references(),
            [(owner, "model-v1", owner.encode()) for owner in owners],
        )
        for owner in owners:
            self.assertEqual(reopened.list_sessions(owner), [])
        selected = next(r for r in reopened.face_references() if r[0] == first)
        self.assertTrue(reopened.remove_face(selected))
        self.assertFalse(reopened.remove_face(selected))
        self.assertEqual(
            self.open_store().face_references(), [(second, "model-v1", second.encode())]
        )

    def test_link_and_removal_preserve_profile_session_and_memory(self):
        profile = resolve_user()
        owner, name = profile.user_id, profile.display_name
        session = self.store.create_session(owner, name)
        self.store.save_summary(owner, session, "Existing topic", 0)
        memory = self.store.save_memory(owner, name, "Saved fact")
        linked = self.store.enroll_face(
            user_id=owner,
            display_name=None,
            pipeline="model-v1",
            seal=lambda _: b"sealed",
            expected=[],
        )
        self.assertEqual(linked, owner)
        self.assertTrue(self.store.remove_face(self.store.face_references()[0]))
        self.store.close()
        reopened = self.open_store()
        self.assertEqual(reopened.face_references(), [])
        self.assertEqual(reopened.list_users(), [(owner, name)])
        self.assertEqual(reopened.active_session_id(owner), session)
        self.assertEqual(reopened.load_summary(owner, session), ("Existing topic", 0))
        self.assertEqual(reopened.list_memories(owner)[0][:2], (memory, "Saved fact"))

    def test_interruption_or_invalid_payload_rolls_back_new_profile(self):
        for seal, error in (
            (Mock(side_effect=KeyboardInterrupt), KeyboardInterrupt),
            (Mock(return_value=b""), StorageError),
        ):
            with self.subTest(error=error), self.assertRaises(error):
                self.store.enroll_face(
                    user_id=None,
                    display_name="Юра",
                    pipeline="model-v1",
                    seal=seal,
                    expected=[],
                )
            self.assertEqual(self.store.list_users(), [])
            self.assertEqual(self.open_store().face_references(), [])

    def test_invalid_profile_choice_never_seals_a_reference(self):
        seal = Mock()
        for owner, name in [(None, None), ("unknown", None), ("unknown", "Юра")]:
            with self.subTest(owner=owner, name=name), self.assertRaises(StorageError):
                self.store.enroll_face(
                    user_id=owner,
                    display_name=name,
                    pipeline="model-v1",
                    seal=seal,
                    expected=[],
                )
        seal.assert_not_called()
        self.assertEqual(self.store.list_users(), [])

    def test_changed_snapshot_or_existing_link_cannot_be_overwritten(self):
        stale = self.store.face_references()
        other = self.open_store()
        owner = other.enroll_face(
            user_id=None,
            display_name="Юра",
            pipeline="model-v1",
            seal=lambda _: b"sealed",
            expected=stale,
        )
        current = other.face_references()
        with self.assertRaises(StorageError):
            self.store.enroll_face(
                user_id=None,
                display_name="Another",
                pipeline="model-v1",
                seal=lambda _: b"other",
                expected=stale,
            )
        with self.assertRaises(StorageError):
            self.store.enroll_face(
                user_id=owner,
                display_name=None,
                pipeline="model-v2",
                seal=lambda _: b"replacement",
                expected=current,
            )
        self.assertEqual(other.list_users(), [(owner, "Юра")])
        self.assertEqual(other.face_references(), current)
