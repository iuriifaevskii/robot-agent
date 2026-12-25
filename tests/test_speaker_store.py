"""Local speaker consent, owner isolation and removal with synthetic vectors."""

import math
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

from robot_agent.camera import PreviewError
from robot_agent.face_store import FaceVault
from robot_agent.faces import DIMENSION, PIPELINE
from robot_agent.interrupt import Interrupted
from robot_agent.speaker_store import SpeakerVault
from robot_agent.storage import StorageError, connect

_MODEL = "speaker-test-v1"
_VECTOR = (1.0, 0.0, 0.0)


class SpeakerStorageTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.keys = root / "private"
        self.path = root / "agent.sqlite3"
        self.store = self.open_store()
        self.faces = FaceVault(self.keys, create=True)
        self.vault = SpeakerVault(self.keys)
        self.owner = self.link()
        (self.face,) = self.store.face_references()
        self.payload = self.vault.seal(self.owner, _MODEL, _VECTOR)

    def open_store(self):
        return self.enterContext(closing(connect(self.path)))

    def link(self, owner=None):
        return self.store.enroll_face(
            user_id=owner,
            display_name="Ada" if owner is None else None,
            pipeline=PIPELINE,
            seal=lambda key: self.faces.seal(key, (1.0,) + (0.0,) * (DIMENSION - 1)),
            expected=self.store.face_references(),
        )

    def enroll(self):
        self.store.enroll_speaker(self.owner, self.face, _MODEL, self.payload)

    def test_restart_and_removal_preserve_face_and_other_owner(self):
        self.assertIsNone(self.store.speaker_reference(self.owner))
        self.enroll()
        other = self.link()
        self.assertIsNone(self.store.speaker_reference(other))
        self.store.close()
        reopened = self.open_store()
        row = reopened.speaker_reference(self.owner)
        self.assertEqual(row, (_MODEL, self.payload))
        self.assertEqual(SpeakerVault(self.keys).open(self.owner, *row), _VECTOR)
        self.assertFalse(reopened.remove_speaker(other, row))
        self.assertTrue(reopened.remove_speaker(self.owner, row))
        reopened.close()
        current = self.open_store()
        self.assertIsNone(current.speaker_reference(self.owner))
        self.assertIn(self.face, current.face_references())
        self.assertEqual(current.list_sessions(self.owner), [])

    def test_replaced_face_revokes_voice_and_blocks_stale_enrollment(self):
        self.enroll()
        self.assertTrue(self.store.remove_face(self.face))
        self.link(self.owner)
        with self.assertRaises(StorageError):
            self.enroll()
        with self.assertRaises(StorageError):
            self.store.enroll_speaker(self.link(), self.face, _MODEL, self.payload)
        self.assertIsNone(self.open_store().speaker_reference(self.owner))

    def test_no_overwrite_or_stale_removal_after_reenrollment(self):
        self.enroll()
        other = self.open_store()
        replacement = self.vault.seal(self.owner, _MODEL, _VECTOR)
        with self.assertRaises(StorageError):
            other.enroll_speaker(self.owner, self.face, _MODEL, replacement)
        stale = self.store.speaker_reference(self.owner)
        self.assertTrue(other.remove_speaker(self.owner, stale))
        other.enroll_speaker(self.owner, self.face, _MODEL, replacement)
        self.assertFalse(self.store.remove_speaker(self.owner, stale))
        self.assertEqual(
            self.store.speaker_reference(self.owner), (_MODEL, replacement)
        )

    def test_lost_access_before_commit_rolls_back_voice_only(self):
        self.store.check_access = Mock(side_effect=[None, Interrupted()])
        with self.assertRaises(Interrupted):
            self.enroll()
        reopened = self.open_store()
        self.assertIsNone(reopened.speaker_reference(self.owner))
        self.assertEqual(reopened.face_references(), [self.face])

    def test_wrong_owner_model_and_tampered_or_face_data_are_rejected(self):
        damaged = bytes([self.payload[0] ^ 1]) + self.payload[1:]
        for owner, model, payload in (
            ("different", _MODEL, self.payload),
            (self.owner, "new-version", self.payload),
            (self.owner, _MODEL, damaged),
            (self.owner, _MODEL, self.payload[:-1]),
            (self.owner, PIPELINE, self.face[2]),
        ):
            with self.assertRaises(PreviewError):
                self.vault.open(owner, model, payload)

    def test_no_invalid_voice_data_or_key_recreation(self):
        for vector in ((), (0.0,), (math.inf,), (math.nan,), (1.0,) * 1025):
            with self.assertRaises(PreviewError):
                self.vault.seal(self.owner, _MODEL, vector)
        data = self.vault.seal(self.owner, _MODEL, (0.0, 2.0))
        self.assertEqual(self.vault.open(self.owner, _MODEL, data), (0.0, 1.0))
        path = self.keys / "faces.key"
        path.unlink()
        with self.assertRaises(PreviewError):
            SpeakerVault(self.keys)
        self.assertFalse(path.exists())
