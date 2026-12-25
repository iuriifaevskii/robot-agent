from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from eval import face_eval
from robot_agent.camera import PreviewError


class FaceEvaluationTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.folder = self.root / "private-person"
        self.folder.mkdir()
        self.model = Mock()
        self.model.extract.side_effect = lambda frame: frame

    def report(self):
        def compare(a, b):
            return 1 - abs(a[0] - b[0]) / 10

        return face_eval.evaluate(self.root, self.model, bytes, compare, 0.5)

    def test_aggregates_same_and_different_pairs_without_exposing_labels(self):
        other = self.root / "other-person"
        other.mkdir()
        (self.folder / "first.png").write_bytes(bytes([1]))
        (self.folder / "second.jpg").write_bytes(bytes([10]))
        (other / "third.JPEG").write_bytes(bytes([6]))
        (other / "not-an-image.png").touch()
        (other / "skip.txt").write_bytes(b"not an image")
        report = self.report()
        self.assertEqual(report["usable_images"], 3)
        self.assertEqual(report["rejected_images"], 1)
        self.assertEqual(report["same_pairs"], 1)
        self.assertEqual(report["different_pairs"], 2)
        self.assertEqual(report["far"], 1)
        self.assertEqual(report["frr"], 1)
        self.assertEqual(report["different_scores"]["min"], 0.5)
        self.assertGreaterEqual(report["extraction_ms"]["median"], 0)
        self.assertGreater(report["peak_rss_mib"], 0)
        self.assertNotIn("private-person", str(report))
        self.assertNotIn("first.png", str(report))

    def test_rejected_frames_and_missing_pairs_have_no_reported_error_rate(self):
        (self.folder / "low-quality.jpg").write_bytes(b"ambiguous")
        self.model.extract.side_effect = None
        self.model.extract.return_value = None
        report = self.report()
        self.assertEqual(report["rejected_images"], 1)
        self.assertIsNone(report["far"])
        self.assertIsNone(report["frr"])

    def test_declining_prevents_sample_reads(self):
        errors = StringIO()
        with (
            redirect_stderr(errors),
            patch.object(Path, "iterdir") as scan,
            self.assertRaises(SystemExit),
        ):
            face_eval.main([str(self.root)])
        scan.assert_not_called()
        self.assertIn("consent", errors.getvalue())
        self.assertNotIn(str(self.root), errors.getvalue())

    def test_symlinks_are_skipped_and_sample_counts_bounded(self):
        outside = self.root / "outside.png"
        outside.write_bytes(b"excluded")
        (self.folder / "link.png").symlink_to(outside)
        self.assertEqual(self.report()["usable_images"], 0)
        for index in range(65):
            (self.folder / f"{index}.jpg").touch()
        with self.assertRaises(PreviewError):
            self.report()
