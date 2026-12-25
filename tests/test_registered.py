"""Exercise the actual registered CLI with scripted local devices and SQLite."""
# ruff: noqa: RUF001

import time
from contextlib import closing, nullcontext
from unittest.mock import Mock

import pytest
from pydantic_ai import ModelRequest, ModelResponse, TextPart, UserPromptPart, models

from robot_agent import chat, cli, onboarding, registered
from robot_agent.agent import ModelReply
from robot_agent.camera import PreviewError
from robot_agent.detection import Detection
from robot_agent.duplex import Capture, DuplexVoice
from robot_agent.face_store import FaceVault
from robot_agent.faces import DIMENSION, PIPELINE, SAMPLES
from robot_agent.interrupt import Interrupted
from robot_agent.spoken import STANDBY
from robot_agent.storage import ConversationStore, StorageError, connect
from robot_agent.usage import UsageCounts
from tests.test_cli import _configure, _isolate_env

_VECTOR = (1.0,) + (0.0,) * (DIMENSION - 1)


class Devices:
    def __init__(self, store, keys):
        self.store = store
        self.keys = keys
        self.watch = Mock(owner=None)
        self.watch.valid.return_value = True
        self.watch.samples.return_value = [_VECTOR] * SAMPLES
        self.watch.resume.return_value = False
        self.camera = Mock(return_value=nullcontext(self.watch))
        self.voice = DuplexVoice(None, Capture(Detection(), lambda _: 0), None)
        self.spoken = []
        self.voice.speak = self.spoken.append
        self.provider = Mock(side_effect=AssertionError("unexpected model request"))

    def known(self, name="Юра"):
        vault = FaceVault(self.keys, create=True)
        self.watch.owner = self.store.enroll_face(
            user_id=None,
            display_name=name,
            pipeline=PIPELINE,
            seal=lambda owner: vault.seal(owner, _VECTOR),
            expected=self.store.face_references(),
        )
        return self.watch.owner

    def run(self, *lines):
        script = iter(lines)

        def listen(*_):
            line = next(script, None)
            if line is None:
                raise KeyboardInterrupt
            self.voice.capture.received = time.monotonic()
            return line() if callable(line) else line

        self.voice.listen = listen
        cli.main(registered=True)
        assert self.voice.capture.permitted is None
        assert self.voice.capture.poll_access is None


@pytest.fixture
def devices(monkeypatch, tmp_path):
    database = _isolate_env(monkeypatch)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    monkeypatch.setenv("AGENT_VOICE_PROFILES", "1")
    monkeypatch.setenv("AGENT_CAMERA_INDEX", "2")
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    monkeypatch.setattr(cli, "resolve_user", Mock(side_effect=AssertionError))
    monkeypatch.setattr(cli, "LocalVoice", Mock())
    with closing(connect(database)) as store:
        rig = Devices(store, tmp_path / "keys")
        monkeypatch.setattr(onboarding, "key_directory", lambda: rig.keys)
        monkeypatch.setattr(registered, "FaceWatch", rig.camera)
        monkeypatch.setattr(chat, "request_reply", rig.provider)
        settings = rig.voice, None, "Робот", 10
        monkeypatch.setattr(cli, "_duplex", lambda *_: nullcontext(settings))
        yield rig


def test_only_wake_activates_camera_and_ambiguity_refuses_once(devices):
    devices.camera.side_effect = PreviewError("unavailable")
    devices.run("Привіт", "Робот, стоп", "Робот", "так")
    devices.camera.assert_called_once_with(2, {})
    assert devices.spoken == [registered.REFUSAL]
    assert devices.store.list_users() == []


@pytest.mark.parametrize("answer", ["Ні", "", "Так?", "Так, але не зараз"])
def test_no_guest_session_or_transcript_on_refusal(devices, answer, capsys):
    _request = "розкажи секрет"
    devices.run(f"Робот, {_request}", answer, "Як справи?")
    assert len(devices.spoken) == 2
    assert devices.spoken[-1] == registered.REFUSAL
    assert devices.store.list_users() == []
    assert devices.store.face_references() == []
    assert _request not in str(capsys.readouterr())
    devices.provider.assert_not_called()


def test_overlap_cannot_supply_consent(devices):
    def early_yes():
        devices.voice.capture.received = 0
        return "Так"

    devices.run("Робот, так", early_yes)
    assert devices.spoken[-1] == registered.REFUSAL
    assert devices.store.list_users() == []


def test_unknown_names_never_link_and_combined_request_is_dropped(devices):
    old = devices.store.create_user("Юра")
    devices.run("Робот, покажи мої факти", "Так", "Юра", "Так", "")
    ((owner, _, _),) = devices.store.face_references()
    assert owner != old
    assert not devices.store.list_sessions(old)
    assert len(devices.store.list_sessions(owner)) == 1
    assert devices.spoken[3:] == ["Привіт, Юра!", STANDBY]
    devices.provider.assert_not_called()


def test_wakes_open_only_matched_owner_and_block_profile_tools(devices):
    first = devices.known()
    devices.store.save_memory(first, "Юра", "private A")
    second = devices.known("Оля")
    devices.store.save_memory(second, "Оля", "private B")
    devices.run("Робот, покажи мої факти", "Перемкни профіль на Юра", "")
    assert devices.spoken[0] == "1. private B"
    assert "вимкнено" in devices.spoken[1]
    assert not devices.store.list_sessions(first)
    devices.watch.owner = first
    devices.run("Робот", "Повтори", "Покажи мої факти", "")
    assert devices.spoken[3:] == [
        "Привіт, Юра!",
        "Ще немає відповіді.",
        "1. private A",
        STANDBY,
    ]
    assert len(devices.store.list_users()) == 2
    devices.provider.assert_not_called()


def test_loss_during_approval_clears_replay_and_resumes_silently(devices):
    owner = devices.known()
    devices.store.save_memory(owner, "Юра", "private A")

    def lost():
        devices.watch.valid.return_value = False
        return "Так"

    def resume(seconds):
        assert seconds == 3
        devices.watch.valid.return_value = True
        return True

    devices.watch.resume.side_effect = resume
    devices.run(
        "Робот, покажи мої факти",
        "Запам'ятай, що я люблю чай.",
        lost,
        "Так",
        "Повтори",
        "",
    )
    assert devices.spoken == [
        "1. private A",
        "Зберегти факт «я люблю чай»?",
        "Ще немає відповіді.",
        STANDBY,
    ]
    assert len(devices.store.list_memories(owner)) == 1
    devices.provider.assert_not_called()


def test_revoked_reference_cannot_be_used_for_a_new_turn(devices):
    owner = devices.known()
    devices.store.save_memory(owner, "Юра", "private A")

    def revoke():
        (row,) = devices.store.face_references()
        assert devices.store.remove_face(row)
        return "Покажи мої факти"

    devices.run("Робот", revoke)
    assert devices.spoken == ["Привіт, Юра!", registered.REFUSAL]


def test_late_reply_after_loss_is_charged_once_and_never_saved(devices, monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_MAX_REQUESTS", "5")
    owner = devices.known()

    def late(_model, user_id, prompt, history, limits):
        assert user_id == owner and prompt.text == "Де мій чай?"
        assert not history and not limits.voice_profiles
        devices.watch.valid.return_value = False
        return ModelReply("private", [], [], UsageCounts(1, 5, 3))

    devices.provider.side_effect = late
    devices.run("Робот, Де мій чай?", "Повтори")
    ((session, _),) = devices.store.list_sessions(owner)
    assert devices.store.session_usage(owner, session) == (1, 5, 3)
    assert devices.store.turn_count(owner, session) == 0
    assert devices.store.load_draft(owner, session) is None
    assert devices.spoken == [registered.REFUSAL]
    devices.provider.assert_called_once()


def test_known_combined_request_uses_only_owner_history_once(devices, monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "1")
    monkeypatch.setattr(chat, "_start_summary", Mock(side_effect=AssertionError))
    for name in ("Юра", "Оля"):
        owner = devices.known(name)
        session = devices.store.ensure_session(owner, name)
        turn = [
            ModelRequest(parts=[UserPromptPart(name)]),
            ModelResponse(parts=[TextPart("OK")]),
        ]
        devices.store.append_turn(owner, session, turn)
        devices.store.save_summary(owner, session, name, 1)
        devices.store.append_turn(owner, session, turn)
    devices.provider.side_effect = None
    devices.provider.return_value = ModelReply(
        "reply", turn, turn, UsageCounts(1, 5, 3)
    )
    devices.run("Робот, Що нового?", "")
    devices.provider.assert_called_once()
    _, user_id, prompt, history, _ = devices.provider.call_args.args
    assert user_id == owner and prompt.summary == "Оля"
    assert history[0].parts[0].content == "Оля" and len(history) == 2
    assert devices.store.turn_count(owner, session) == 3
    assert devices.spoken == ["reply", STANDBY]


def test_loss_before_commit_rolls_back_personal_change(devices):
    store = devices.store
    owner = devices.known()
    store.check_access = Mock(side_effect=[None, Interrupted()])
    with pytest.raises(Interrupted):
        store.save_memory(owner, "Юра", "private")
    assert not store.list_memories(owner)


def test_failed_usage_write_still_blocks_the_next_wake(devices, monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_MAX_REQUESTS", "5")
    monkeypatch.setattr(
        ConversationStore, "add_session_usage", Mock(side_effect=StorageError)
    )
    devices.known()
    devices.provider.side_effect = None
    devices.provider.return_value = ModelReply("ok", [], [], UsageCounts(1, 2, 3))
    devices.run("Робот, Що нового?", "", "Робот, Як справи?", "")
    devices.provider.assert_called_once()
