import math
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent.camera import PreviewError
from robot_agent.face_store import FaceVault
from robot_agent.faces import (
    DIMENSION,
    PIPELINE,
    SAMPLES,
    FaceModel,
    match,
    normalize,
    reference,
)


def vector(x, y):
    return normalize([x, y] + [0] * (DIMENSION - 2))


A = vector(1, 0)
B = vector(0, 1)


class FaceTests(TestCase):
    def test_match_requires_a_consistent_distinct_winner(self):
        self.assertEqual(match([A] * SAMPLES, {"one": A, "two": B}), "one")
        self.assertIsNone(match([A] * SAMPLES, {}))
        self.assertIsNone(match([A] * SAMPLES, {"two": B}))
        self.assertIsNone(match([A] * SAMPLES, {"one": A, "two": vector(1, 0.1)}))
        self.assertIsNone(match([A] * SAMPLES, {"one": A, "two": A}))
        self.assertIsNone(
            match([vector(0.9, 1)] * 4 + [vector(1, 0.9)], {"one": A, "two": B})
        )

    def test_changed_subject_and_invalid_features_are_rejected(self):
        for samples in ([A] * (SAMPLES - 1), [A] * (SAMPLES - 1) + [B]):
            with self.assertRaises(PreviewError):
                reference(samples)
        for values in ([0] * DIMENSION, [math.nan] * DIMENSION, [1] * 512):
            with self.assertRaises(PreviewError):
                normalize(values)

    def test_quality_and_single_face_gate_precede_extraction(self):
        cv = Mock()
        with patch("robot_agent.faces.verify_model"):
            model = FaceModel(cv, detector=Mock())
        frame = Mock(shape=(360, 640, 3))
        row = [50, 50, 100, 100] + [0] * 10 + [0.97]
        small = [20, 20, 30, 30, 0.97]
        for rows in (None, [row, row], [small], [[*row[:-1], 0.84]]):
            model.detector.detect.return_value = (1, rows)
            self.assertIsNone(model.extract(frame))
        model.encoder.alignCrop.assert_not_called()
        model.detector.detect.return_value = 1, [row]
        cv.cvtColor.return_value.mean.return_value = 10
        self.assertIsNone(model.extract(frame))
        cv.cvtColor.return_value.mean.return_value = 120
        cv.Laplacian.return_value.var.return_value = 1
        self.assertIsNone(model.extract(frame))
        model.encoder.feature.assert_not_called()
        cv.Laplacian.return_value.var.return_value = 75
        model.encoder.feature.return_value.ravel.return_value = A
        self.assertEqual(model.extract(frame), A)
        model.encoder.alignCrop.assert_called_with(frame, row)
        cv.flip.assert_not_called()


class VaultTests(TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "private"
        self.vault = FaceVault(self.path, create=True)

    def test_binding_rejects_swapped_owners_versions_and_corrupt_rows(self):
        payload = self.vault.seal("one", A)
        self.assertNotEqual(payload, self.vault.seal("one", A))
        reopened = FaceVault(self.path)
        self.assertEqual(reopened.open("one", PIPELINE, payload), A)
        for owner, version, blob in (
            ("two", PIPELINE, payload),
            ("one", "same-size-other-model", payload),
            ("one", PIPELINE, payload[:-1]),
            ("one", PIPELINE, payload[:-1] + bytes([payload[-1] ^ 1])),
        ):
            with self.assertRaises(PreviewError):
                reopened.open(owner, version, blob)

    def test_missing_or_accessible_key_fails_closed(self):
        key = self.path / "faces.key"
        self.assertEqual(key.stat().st_mode & 0o777, 0o600)
        key.chmod(0o644)
        with self.assertRaises(PreviewError):
            FaceVault(self.path)
        key.unlink()
        with self.assertRaises(PreviewError):
            FaceVault(self.path)
        self.assertFalse(key.exists())

    def test_interrupted_first_key_generation_can_be_retried(self):
        path = self.path / "fresh"
        with (
            patch("robot_agent.face_store.os.fsync", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            FaceVault(path, create=True)
        self.assertEqual(list(path.iterdir()), [])
        vault = FaceVault(path, create=True)
        self.assertEqual(vault.open("a", PIPELINE, vault.seal("a", A)), A)
