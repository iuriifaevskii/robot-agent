"""Simulate three local voice samples without a microphone, camera or provider."""

import os
import sys
from contextlib import closing, nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

from robot_agent import duplex, speaker_cli
from robot_agent.camera import PreviewError
from robot_agent.face_store import FaceVault
from robot_agent.faces import DIMENSION, PIPELINE
from robot_agent.interrupt import Interrupted
from robot_agent.speaker_store import SpeakerVault
from robot_agent.storage import connect

_VECTOR = (1.0, 0.0, 0.0)
_MODEL = "test-voice-v1"


class SpeakerCliTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.db = root / "test.sqlite3"
        self.store = self.enterContext(closing(connect(self.db)))
        self.keys = root / "private"
        faces = FaceVault(self.keys, create=True)
        self.owner = self.store.enroll_face(
            user_id=None,
            display_name="Ada",
            pipeline=PIPELINE,
            seal=lambda key: faces.seal(key, (1.0,) + (0.0,) * (DIMENSION - 1)),
            expected=[],
        )
        self.output = self.enterContext(redirect_stdout(StringIO()))
        self.errors = self.enterContext(redirect_stderr(StringIO()))
        self.enterContext(patch.dict(os.environ, {}, clear=True))
        self.enterContext(patch.object(speaker_cli, "key_directory", lambda: self.keys))
        self.settings = self.enterContext(patch.object(speaker_cli, "dotenv_values"))
        self.settings.return_value = {
            "AGENT_CAMERA_INDEX": "2",
            "AGENT_VAD_MODEL": "private-vad.onnx",
        }
        self.watch = Mock(owner=self.owner)
        self.watch.valid.return_value = True
        self.camera = self.enterContext(patch.object(speaker_cli, "FaceWatch"))
        self.camera.return_value = nullcontext(self.watch)
        self.capture = Mock()
        self.capture.next_clip.return_value = (b"private-pcm", False)
        self.capture.cancelled.return_value = False
        self.mic = self.enterContext(patch.object(duplex, "microphone"))
        self.mic.return_value = nullcontext(self.capture)
        self.model = Mock()
        self.model.sample.return_value = _VECTOR
        self.engine = Mock(PIPELINE=_MODEL)
        self.engine.SpeakerModel.return_value = self.model
        self.engine.reference.return_value = _VECTOR
        self.enterContext(patch.dict(sys.modules, {"robot_agent.speaker": self.engine}))

    def command(self, answer="YES", action="enroll", flags=()):
        args = ["--db", str(self.db), *flags, action, "--user-id", self.owner]
        with patch("builtins.input", return_value=answer):
            return speaker_cli.main(args)

    def test_decline_uses_no_sensors_model_or_voice_reference(self):
        self.assertEqual(self.command("no"), 1)
        self.camera.assert_not_called()
        self.mic.assert_not_called()
        self.engine.SpeakerModel.assert_not_called()
        self.assertIsNone(self.store.speaker_reference(self.owner))

    def test_wrong_or_missing_face_never_opens_microphone(self):
        for owner in ("different", None):
            self.watch.owner = owner
            self.assertEqual(self.command(), 1)
        self.mic.assert_not_called()
        self.assertIsNone(self.store.speaker_reference(self.owner))

    def test_three_fresh_values_and_removal_without_devices(self):
        faces = self.store.face_references()
        self.assertEqual(self.command(), 0)
        self.assertEqual(self.camera.call_args.args[0], 2)
        self.assertEqual(self.mic.call_args.args[1], Path("private-vad.onnx"))
        self.assertEqual(self.capture.permitted, self.watch.valid)
        self.assertEqual(
            self.capture.method_calls,
            [call.discard(), call.next_clip(15), call.cancelled()] * 3,
        )
        self.engine.reference.assert_called_once_with([_VECTOR] * 3)
        self.assertEqual(self.model.sample.call_count, 3)
        self.assertNotIn("private-pcm", self.output.getvalue() + self.errors.getvalue())
        row = self.store.speaker_reference(self.owner)
        self.assertEqual(SpeakerVault(self.keys).open(self.owner, *row), _VECTOR)
        self.assertEqual(self.command(), 1)
        self.settings.reset_mock()
        with patch.dict(sys.modules, {"robot_agent.speaker": None}):
            self.assertEqual(self.command("no", "forget"), 1)
            self.assertEqual(self.store.speaker_reference(self.owner), row)
            self.assertEqual(self.command(action="forget"), 0)
        self.settings.assert_not_called()
        self.camera.assert_called_once()
        self.mic.assert_called_once()
        self.assertIsNone(self.store.speaker_reference(self.owner))
        self.assertEqual(self.store.face_references(), faces)
        self.assertEqual(self.store.list_sessions(self.owner), [])

    def test_loss_before_commit_after_all_samples_leaves_no_template(self):
        def lose_face(_):
            self.watch.valid.return_value = False
            return _VECTOR

        self.engine.reference.side_effect = lose_face
        os.environ["AGENT_CAMERA_INDEX"] = "3"
        self.assertEqual(self.command(flags=("--camera", "4")), 1)
        self.assertEqual(self.camera.call_args.args[0], 4)
        self.assertEqual(self.model.sample.call_count, 3)
        self.assertIsNone(self.store.speaker_reference(self.owner))

    def test_loss_while_listening_and_revoked_face_cancel_sampling(self):
        self.capture.next_clip.side_effect = Interrupted()
        self.assertEqual(self.command(), 1)

        def remove_face(_):
            self.store.remove_face(self.store.face_references()[0])
            return b"unused", False

        self.capture.next_clip.side_effect = remove_face
        self.assertEqual(self.command(), 1)
        self.model.sample.assert_not_called()
        self.assertIsNone(self.store.speaker_reference(self.owner))

    def test_timeout_overlap_and_bad_audio_cannot_enroll(self):
        for item in (None, (b"", False), (b"uncertain", True)):
            self.capture.next_clip.return_value = item
            self.assertEqual(self.command(), 1)
        self.model.sample.assert_not_called()
        self.capture.next_clip.return_value = (b"noisy", False)
        self.model.sample.side_effect = PreviewError("Unclear voice")
        self.assertEqual(self.command(), 1)
        self.assertIsNone(self.store.speaker_reference(self.owner))
