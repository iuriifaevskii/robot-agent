import math
import os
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

        def interrupt(*args, **kwargs):
            self.store.remove_face(self.store.face_references()[0])
            return [_A] * SAMPLES

        self.capture.side_effect = interrupt
        self.assertEqual(self.command("identify"), 1)
        self.assertEqual(self.output.getvalue(), "")

    def test_stale_forget_never_deletes_replaced_reference(self):
        self.assertEqual(self.command("enroll", "--new", inputs=["Юра", "YES"]), 0)
        old = self.store.face_references()[0]
        owner = old[0]

        def replace(prompt):
            self.store.remove_face(old)
            self.store.enroll_face(
                user_id=owner,
                display_name=None,
                pipeline=old[1],
                seal=lambda key: b"replacement",
                expected=[],
            )
            return "YES"

        self.assertEqual(self.command("forget", "--user-id", owner, inputs=replace), 1)
        self.assertEqual(self.store.face_references()[0][-1], b"replacement")

    def test_rejects_duplicate_centroid_even_if_samples_are_below_threshold(self):
        self.assertEqual(self.command("enroll", "--new", inputs=["Юра", "YES"]), 0)
        samples = []
        for index in range(SAMPLES):
            vector = [0.49, 0.60] + [0.0] * (DIMENSION - 2)
            vector[index + 2] = math.sqrt(1 - 0.49**2 - 0.60**2)
            samples.append(tuple(vector))
        self.capture.side_effect = [samples]
        self.assertEqual(self.command("enroll", "--new", inputs=["New", "YES"]), 1)
        self.assertEqual(len(self.store.list_users()), 1)

    def test_agent_database_setting_and_explicit_override(self):
        config = {"AGENT_DB_PATH": "x"}
        with (
            patch.dict(os.environ, {}, clear=True),
            patch.object(face_cli, "dotenv_values", return_value=config),
        ):
            self.assertEqual(face_cli._database_path(None), Path("x"))
            os.environ["AGENT_DB_PATH"] = "y"
            self.assertEqual(face_cli._database_path(None), Path("y"))
            self.assertEqual(face_cli._database_path(self.db), self.db)
            args = ["--db", str(self.db) + ".missing", "profiles"]
            self.assertEqual(face_cli.main(args), 1)
