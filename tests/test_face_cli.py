import sys
from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from robot_agent import face_cli
from robot_agent.camera import PreviewError
from robot_agent.faces import DIMENSION, SAMPLES
from robot_agent.identity import resolve_user
from robot_agent.storage import connect

_A = (1.0,) + (0.0,) * (DIMENSION - 1)
_B = (0.0, 1.0) + (0.0,) * (DIMENSION - 2)


class FaceCliTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.db = root / "test.sqlite3"
        self.keys = root / "private"
        self.store = self.enterContext(closing(connect(self.db)))
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))
        self.capture = self.enterContext(patch.object(face_cli, "capture"))
        self.enterContext(patch.object(face_cli, "_key_directory", lambda: self.keys))
        self.enterContext(patch.dict(sys.modules, cv2=Mock(error=RuntimeError)))

    def command(self, *args, inputs=(), sample=_A):
        self.output.seek(0)
        self.output.truncate()
        self.capture.return_value = [sample] * SAMPLES
        with patch("builtins.input", side_effect=inputs):
            return face_cli.main(["--db", str(self.db), *args])

    def test_same_name_distinct_owners_restart_duplicate_and_forget(self):
        for sample in (_A, _B):
            inputs = ["Юра", "YES"]
            code = self.command("enroll", "--new", inputs=inputs, sample=sample)
            self.assertEqual(code, 0)
        users = self.store.list_users()
        self.assertEqual(len(users), 2)
        for (owner, _), sample in zip(users, (_A, _B), strict=True):
            self.assertEqual(self.command("identify", sample=sample), 0)
            self.assertIn(owner, self.output.getvalue())
            self.assertEqual(self.store.list_sessions(owner), [])
        self.assertEqual(self.command("enroll", "--new", inputs=["Юра", "YES"]), 1)
        self.assertEqual(self.store.list_users(), users)
        first = users[0][0]
        self.assertEqual(self.command("forget", "--user-id", first, inputs=["YES"]), 0)
        self.assertEqual(self.command("identify"), 1)
        self.assertEqual(self.output.getvalue(), "")
        self.assertEqual(self.command("identify", sample=_B), 0)
        self.assertEqual(self.store.list_users(), users)

    def test_link_preserves_history_and_refuses_automatic_replacement(self):
        profile = resolve_user()
        owner = profile.user_id
        session = self.store.create_session(owner, profile.display_name)
        args = "enroll", "--user-id", owner
        self.assertEqual(self.command(*args, inputs=["YES"]), 0)
        self.assertEqual(self.command(*args, sample=_B), 1)
        self.assertEqual(self.command("identify"), 0)
        self.assertIn(owner, self.output.getvalue())
        self.assertEqual(self.store.active_session_id(owner), session)
        self.assertEqual(self.command("profiles"), 0)
        self.assertIn("linked", self.output.getvalue())

    def test_decline_cancel_and_unknown_target_leave_no_data(self):
        self.assertEqual(self.command("enroll", "--new", inputs=["Юра", "NO"]), 1)
        self.assertEqual(self.command("enroll", "--user-id", "absent"), 1)
        self.assertEqual(self.command("identify"), 1)
        self.capture.assert_not_called()
        for error in (PreviewError("Multiple faces"), KeyboardInterrupt, EOFError):
            self.capture.side_effect = error
            code = self.command("enroll", "--new", inputs=["Юра", "YES"])
            self.assertEqual(code, 1)
        self.assertFalse(self.keys.exists())
        self.assertEqual(self.store.face_references(), [])
        self.assertEqual(self.store.list_users(), [])

    def test_removal_during_identification_blocks_stale_result(self):
        self.assertEqual(self.command("enroll", "--new", inputs=["Юра", "YES"]), 0)
        owner = self.store.list_users()[0][0]

        def interrupt(*args, **kwargs):
            self.store.remove_face(owner)
            return [_A] * SAMPLES

        self.capture.side_effect = interrupt
        self.assertEqual(self.command("identify"), 1)
        self.assertEqual(self.output.getvalue(), "")
