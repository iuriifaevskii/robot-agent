"""Exercise the actual registered CLI with scripted local devices and SQLite."""
# ruff: noqa: RUF001

import time
from contextlib import closing, nullcontext
from functools import partial
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from dotenv import dotenv_values
from pydantic_ai import ModelRequest, ModelResponse, TextPart, UserPromptPart, models

from robot_agent import (
    background,
    chat,
    cli,
    neck,
    objects_runtime,
    onboarding,
    registered,
    speaker,
    speaker_enrollment,
)
from robot_agent.agent import AgentRequestError, ModelReply
from robot_agent.camera import PreviewError
from robot_agent.cloud_stt import CloudSTT, Result, cloud_stt
from robot_agent.context import recent_turns
from robot_agent.detection import FRAME, FRAME_MS, Detection
from robot_agent.duplex import ECHO_SECONDS, Capture, DuplexVoice
from robot_agent.eyes import Eye
from robot_agent.face_store import FaceVault
from robot_agent.faces import DIMENSION, PIPELINE, SAMPLES
from robot_agent.interrupt import Interrupted
from robot_agent.objects import Box, Observation
from robot_agent.speaker_store import SpeakerVault
from robot_agent.spoken import NO_FACTS, NOT_HEARD, STANDBY
from robot_agent.storage import ConversationStore, StorageError, connect
from robot_agent.usage import UsageCounts
from robot_agent.voice import SpeechTooLong, TranscriptionError
from tests.test_cli import _configure, _exchange, _isolate_env
from tests.test_room_voice import RoomSim, build

_VECTOR = (1.0,) + (0.0,) * (DIMENSION - 1)


class Devices:
    def __init__(self, store, keys):
        self.store = store
        self.keys = keys
        self.watch = Mock(owner=None)
        self.watch.valid.return_value = True
        self.watch.bind_enrolled.side_effect = self.bind
        self.watch.samples.return_value = [_VECTOR] * SAMPLES
        self.watch.resume.return_value = False
        self.camera = Mock(return_value=nullcontext(self.watch))
        self.voice = DuplexVoice(None, Capture(Detection(), lambda _: 0), None)
        self.spoken = []
        self.voice.speak = self.spoken.append
        self.provider = Mock(side_effect=AssertionError("unexpected model request"))

    def bind(self, owner, _vector):
        self.watch.owner = owner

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

    def run(self, *lines, registered=True, pi=False):
        script = iter(lines)

        def listen(*_):
            line = next(script, None)
            if line is None:
                raise KeyboardInterrupt
            self.voice.capture.received = time.monotonic()
            if isinstance(line, tuple):
                line, self.voice._sample = line
            return line() if callable(line) else line

        self.voice.listen = listen
        self.voice.listen_once = listen
        cli.main(registered=registered, pi=pi)
        assert self.voice.capture.permitted is None
        assert self.voice.capture.poll_access is None


@pytest.fixture
def devices(monkeypatch, tmp_path):
    database = _isolate_env(monkeypatch)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    monkeypatch.setenv("AGENT_VOICE_CONFIRMATIONS", "1")
    monkeypatch.setenv("AGENT_VOICE_PROFILES", "1")
    monkeypatch.setenv("AGENT_CAMERA_INDEX", "2")
    monkeypatch.setenv("AGENT_CAMERA_BACKEND", "opencv")
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    monkeypatch.setattr(cli, "resolve_user", Mock(side_effect=AssertionError))
    monkeypatch.setattr(cli, "LocalVoice", Mock())
    monkeypatch.setattr(registered, "check_face_setup", lambda: None)
    monkeypatch.setattr(speaker_enrollment, "installed", lambda: False)
    monkeypatch.setattr(registered.ObjectReader, "available", lambda _: True)
    with closing(connect(database)) as store:
        rig = Devices(store, tmp_path / "keys")
        monkeypatch.setattr(onboarding, "key_directory", lambda: rig.keys)
        monkeypatch.setattr(registered, "FaceWatch", rig.camera)
        monkeypatch.setattr(chat, "request_reply", rig.provider)
        settings = rig.voice, None, "Робот", 10
        monkeypatch.setattr(cli, "_duplex", lambda *_: nullcontext(settings))
        yield rig


@pytest.mark.parametrize(
    ("mode", "pi", "explicit"),
    [("robot", False, False), ("robot", True, False), ("voice", False, True)],
)
def test_robot_mode_wakes_a_verified_user(devices, monkeypatch, mode, pi, explicit):
    monkeypatch.setenv("AGENT_MODE", mode)
    owner = devices.known()
    devices.store.save_memory(owner, "Юра", "private")
    expressions = []
    devices.voice.eyes = expressions.append
    devices.run("Привіт", "Робот, покажи мої факти", "", registered=explicit, pi=pi)
    assert devices.spoken == ["1. private", STANDBY]
    assert Eye.HAPPY in expressions
    devices.camera.assert_called_once()
    devices.provider.assert_not_called()


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("AGENT_MODE", "robto"),
        ("AGENT_SUMMARY_ON_STANDBY", "yes"),
        ("AGENT_FACE_RECOGNITION", "0"),
        ("AGENT_SPEAKER_VERIFICATION", "yes"),
        ("AGENT_VOICE_CONFIRMATIONS", "yes"),
        ("AGENT_OBJECT_RECOGNITION", "2"),
        ("AGENT_CAMERA_INDEX", "-1"),
    ],
)
def test_bad_robot_settings_never_open_a_session(monkeypatch, setting, value, capsys):
    database = _isolate_env(monkeypatch)
    monkeypatch.setenv("AGENT_MODE", "robot")
    monkeypatch.setenv(setting, value)
    with pytest.raises(SystemExit, match="1"):
        cli.main()
    assert setting in capsys.readouterr().err
    assert not database.exists()


@pytest.mark.parametrize("missing", ["requirements-camera.txt", "YuNet"])
def test_missing_face_setup_aborts_before_listening(
    monkeypatch, tmp_path, capsys, missing
):
    database = _isolate_env(monkeypatch)
    monkeypatch.setenv("AGENT_MODE", "robot")
    monkeypatch.chdir(tmp_path)
    error = ImportError if missing == "requirements-camera.txt" else None
    monkeypatch.setattr(registered, "import_module", Mock(side_effect=error))
    microphone = Mock(side_effect=AssertionError)
    monkeypatch.setattr(cli, "_duplex", microphone)
    with pytest.raises(SystemExit, match="1"):
        cli.main()
    assert missing in capsys.readouterr().err
    assert not database.exists()
    microphone.assert_not_called()


def test_only_wake_activates_camera_and_ambiguity_refuses_once(devices):
    devices.camera.side_effect = PreviewError("unavailable")
    devices.run("Привіт", "Робот, стоп", "Робот", "так")
    devices.camera.assert_called_once_with(2, {}, backend="opencv")
    assert devices.spoken == [registered.REFUSAL]
    assert devices.store.list_users() == []


@pytest.mark.parametrize(
    "answer", ["Ні", "Стоп!", "Так, але не зараз", "Скасуй реєстрацію."]
)
def test_no_guest_session_or_transcript_on_refusal(devices, answer, capsys):
    _request = "розкажи секрет"
    devices.run(f"Робот, {_request}", answer, "Як справи?")
    assert len(devices.spoken) == 2
    assert "профіль не створюю" in devices.spoken[-1]
    assert devices.store.list_users() == []
    assert devices.store.face_references() == []
    assert _request not in str(capsys.readouterr())
    devices.provider.assert_not_called()


@pytest.mark.parametrize("answer", ["", "Так?", "Робот, так", "Неоднозначно"])
def test_unclear_setup_is_bounded_and_private(devices, answer):
    reports = []
    devices.voice.report = reports.append
    devices.run("Робот", answer, answer, "Так", "Юра", "Так")
    assert len(devices.spoken) == 3
    assert "Профіль не створено" in devices.spoken[-1]
    assert not answer or answer not in str(reports)
    devices.watch.samples.assert_not_called()
    assert not devices.store.list_users()
    devices.provider.assert_not_called()


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (None, "no speech detected"),
        (TranscriptionError, "transcription failed"),
        (SpeechTooLong, "reply too long"),
    ],
)
def test_missed_answer_can_recover_without_another_wake(devices, error, reason):
    reports = []
    devices.voice.report = reports.append

    def missed():
        devices.voice.capture.received = 0
        if error:
            raise error("private detail")
        return None

    devices.run("Робот", missed, "Так, погоджуюсь.", "Юрій", "Підтверджую!", "")
    assert any(reason in line for line in reports)
    assert "private detail" not in str(reports) and "Юрій" not in str(reports)
    assert devices.spoken[-2:] == ["Привіт, Юрій!", STANDBY]
    assert len(devices.store.list_users()) == 1
    devices.camera.assert_called_once()
    devices.provider.assert_not_called()


def test_face_loss_during_setup_explains_how_to_restart(devices):
    def leave():
        devices.watch.valid.return_value = False
        return "Так."

    devices.run("Робот", leave, "Юра", "Так")
    assert len(devices.spoken) == 2
    assert "кадрі" in devices.spoken[-1]
    devices.watch.samples.assert_not_called()
    assert not devices.store.list_users()
    devices.provider.assert_not_called()


def test_noise_during_prompt_cannot_supply_consent_or_abort_setup(devices):
    capture = devices.voice.capture
    capture.score = lambda audio: float(audio.any())

    def speak(question):
        devices.spoken.append(question)
        start = time.monotonic()
        for i, value in enumerate([5000] * 10 + [0] * 20):
            block = value.to_bytes(2, "little") * FRAME
            capture.process(start + i * FRAME_MS / 1000, block)
        assert not capture.cancelled()
        assert capture.stats.clips == 0

    devices.voice.speak = speak
    devices.run("Робот", "Ні")
    devices.watch.samples.assert_not_called()
    assert not devices.store.list_users()
    devices.provider.assert_not_called()


@pytest.mark.parametrize("early", [True, False])
def test_overlap_and_late_answers_cannot_supply_consent(devices, monkeypatch, early):
    clock = Mock()
    clock.monotonic.return_value = time.monotonic()
    monkeypatch.setattr(registered, "time", clock)

    def invalid_yes():
        offset = -1 if early else registered.CONFIRM_SECONDS + 1
        devices.voice.capture.received = clock.monotonic() + offset
        return "Так"

    devices.run("Робот, так", invalid_yes, invalid_yes, "Юра", "Так")
    assert "Профіль не створено" in devices.spoken[-1]
    assert all("Як тебе називати" not in line for line in devices.spoken)
    assert devices.store.list_users() == []


def test_in_time_answer_survives_slow_transcription(devices, monkeypatch):
    clock = Mock()
    clock.monotonic.return_value = time.monotonic()
    monkeypatch.setattr(registered, "time", clock)

    def delayed(answer):
        def transcribe():
            devices.voice.capture.received = clock.monotonic() + 1
            clock.monotonic.return_value += registered.CONFIRM_SECONDS + 2
            return answer

        return transcribe

    devices.run("Робот", delayed("Так."), delayed("Юра"), delayed("Так."), "")
    assert devices.spoken[-2:] == ["Привіт, Юра!", STANDBY]
    assert len(devices.store.list_users()) == 1


@pytest.fixture
def robot_example():
    template = Path(__file__).resolve().parents[1] / ".env.example"
    return dotenv_values(template, interpolate=False)


def test_robot_example_needs_only_one_openai_key(robot_example, tmp_path):
    assert robot_example["AGENT_MODE"] == "robot"
    assert robot_example["AGENT_STT_FALLBACK"] == "local"
    assert robot_example["AGENT_WHISPER_MODEL"] == ".voice-models/ggml-base.bin"
    assert robot_example["AGENT_AUDIO_AEC"] == "local"
    assert robot_example["OPENAI_MODEL"]
    for key, value in robot_example.items():
        if key.endswith(("_API_KEY", "_PORT")):
            assert value == ""
    settings = robot_example | {"OPENAI_API_KEY": "test-key"}
    client = cloud_stt(settings, tmp_path / "test.sqlite3")
    assert client.available and client.provider == "openai"


def test_short_reply_needs_a_fresh_clip_outside_echo(
    devices, monkeypatch, robot_example
):
    config = Detection.from_settings(robot_example)
    assert config == Detection(0.60, 550, 320, 320)
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim, config=config)
    monkeypatch.setattr(registered, "time", sim)
    agent = registered.RegisteredVoice(room, devices.store, Mock(), 0)
    prompts = []
    listening = []

    def speak(question):
        prompts.append((sim.now, question))
        sim.capture.gate.audible_until = sim.now
        if len(prompts) == 1:
            sim.talk(sim.now + 0.1, 0.192)
        sim.talk(sim.now + 0.5, 0.192)

    def show(eye):
        if eye == Eye.LISTENING:
            listening.append(sim.now)

    room.speak = speak
    room.eyes = show
    room.engine.transcribe_pcm.side_effect = ["Так.", "Юра.", "Так."]
    profile = onboarding.enroll_by_voice(
        devices.store,
        devices.watch,
        onboarding.FaceQuestions(agent._ask, confirmations=True),
        expected=[],
        cancelled=sim.capture.cancelled,
    )
    assert len(prompts) == len(listening) == 3
    assert room.engine.transcribe_pcm.call_count == 3
    assert "ім'я" in prompts[1][1]
    for (end, _), cue in zip(prompts, listening, strict=True):
        assert cue >= end + ECHO_SECONDS
    assert profile.display_name == "Юра"
    devices.watch.samples.assert_called_once_with()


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
    summary = Mock()
    monkeypatch.setattr(chat, "request_summary", summary)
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
    summary.assert_not_called()


def _summary_session(devices, monkeypatch, count, *, answer="ok"):
    _configure(monkeypatch)
    monkeypatch.setenv("AGENT_VOICE_CONFIRMATIONS", "0")
    monkeypatch.setenv("AGENT_MAX_HISTORY_TURNS", "12")
    monkeypatch.setenv("AGENT_MAX_REQUEST_INPUT_TOKENS", "16000")
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "5")
    monkeypatch.setenv("AGENT_SESSION_MAX_REQUESTS", "30")
    owner = devices.known()
    key = owner, devices.store.ensure_session(owner, "Юра")
    for number in range(1, count + 1):
        devices.store.append_turn(*key, _exchange(f"Q{number}", answer))

    def respond(_model, user_id, prompt, history, limits):
        assert user_id == owner
        turn = _exchange(prompt.text, "reply")
        kept = recent_turns([*history, *turn], limits.max_history_turns)
        return ModelReply("reply", kept, turn, UsageCounts(1, 5, 3))

    devices.provider.side_effect = respond
    summary = Mock(return_value=("private summary", UsageCounts(1, 7, 2)))
    monkeypatch.setattr(chat, "request_summary", summary)
    return key, summary


def test_robot_rolls_after_turn_17_without_delaying_speech(devices, monkeypatch):
    key, summary = _summary_session(devices, monkeypatch, 15)
    started, release = Event(), Event()
    jobs = []
    start = background.start

    def track(work):
        job = start(work)
        jobs.append(job)
        return job

    def slow(_model, _previous, _transcript, limits):
        started.set()
        assert release.wait(5)
        limits.check_active()
        return summary.return_value

    def next_question():
        assert devices.spoken == ["reply", "reply"]
        assert started.wait(5)
        assert devices.store.load_summary(*key) is None
        release.set()
        jobs[0].result(timeout=5)
        return "Q18"

    summary.side_effect = slow
    monkeypatch.setattr(background, "start", track)
    devices.run("Робот, Q16", "Q17", next_question, "")
    summary.assert_called_once()
    transcript = summary.call_args.args[2]
    assert transcript.splitlines()[::2] == [f"User: Q{i}" for i in range(1, 6)]
    _, _, prompt, history, _ = devices.provider.call_args.args
    assert prompt.summary == "private summary" and not prompt.pending
    assert len(history) == 24 and history[0].parts[0].content == "Q6"
    assert devices.store.load_summary(*key) == ("private summary", 5)
    assert devices.store.session_usage(*key) == (4, 22, 11)


def test_robot_discards_late_summary_and_catches_up_on_return(devices, monkeypatch):
    key, summary = _summary_session(devices, monkeypatch, 16)
    started, release, cancelled = Event(), Event(), Event()

    def late(_model, _previous, _transcript, limits):
        started.set()
        assert release.wait(5)
        if limits.cancelled():
            cancelled.set()
        return "late result", UsageCounts(1, 7, 2)

    def leave():
        assert started.wait(5)
        devices.watch.valid.return_value = False
        release.set()
        assert cancelled.wait(5)
        return "Q18"

    summary.side_effect = late
    devices.run("Робот, Q17", leave)
    assert devices.store.load_summary(*key) is None
    assert devices.store.turn_count(*key) == 17
    assert "late result" not in devices.spoken
    assert devices.store.session_usage(*key) == (2, 12, 5)

    summary.side_effect = None
    devices.watch.valid.return_value = True
    monkeypatch.setenv("AGENT_SUMMARY_ON_STANDBY", "1")
    devices.run("Робот, Q18", "До побачення")
    assert devices.provider.call_args.args[2].pending[0].startswith("User: Q1\n")
    first, last = summary.call_args_list[1:]
    assert first.args[1] == "" and first.args[2].startswith("User: Q1\n")
    assert "User: Q6\n" in first.args[2] and "User: Q7\n" not in first.args[2]
    assert last.args[2].startswith("User: Q7\n")
    assert devices.store.load_summary(*key) == ("private summary", 18)
    assert devices.spoken[-1] == STANDBY


def test_robot_session_switch_cancels_and_charges_only_old_job(devices, monkeypatch):
    key, summary = _summary_session(devices, monkeypatch, 16)
    started = Event()

    def late(_model, _previous, _transcript, limits):
        started.set()
        deadline = time.monotonic() + 5
        while not limits.cancelled():
            assert time.monotonic() < deadline
            time.sleep(0.01)
        return "late result", UsageCounts(1, 7, 2)

    def switch():
        assert started.wait(5)
        return "Почни нову розмову"

    summary.side_effect = late
    devices.run("Робот, Q17", switch, "Перша репліка", "")
    owner, old_session = key
    new_session = devices.store.active_session_id(owner)
    assert new_session and new_session != old_session
    assert devices.store.session_usage(*key) == (2, 12, 5)
    assert devices.store.session_usage(owner, new_session) == (1, 5, 3)
    assert devices.store.load_summary(*key) is None
    assert devices.store.load_summary(owner, new_session) is None
    _, _, prompt, history, _ = devices.provider.call_args.args
    assert not prompt.summary and not prompt.pending and not history


@pytest.mark.parametrize("boundary", ["До побачення", ""])
def test_summary_at_standby_is_reused_on_next_wake(devices, monkeypatch, boundary):
    key, summary = _summary_session(devices, monkeypatch, 0)
    monkeypatch.setenv("AGENT_SUMMARY_ON_STANDBY", "1")
    devices.run(
        "Робот, Q1",
        "Q2",
        "Q3",
        "Q4",
        "Q5",
        boundary,
        "Робот, До побачення",
        "Робот, Q6",
        "",
    )
    summary.assert_called_once()
    assert devices.spoken.count(STANDBY) == 3
    assert devices.store.load_summary(*key) == ("private summary", 5)
    _, _, prompt, history, _ = devices.provider.call_args.args
    assert prompt.summary == "private summary" and not prompt.pending
    assert history == [] and devices.store.turn_count(*key) == 6


@pytest.mark.parametrize("reason", ["disabled", "off", "short", "no chat", "lost"])
def test_robot_skips_ineligible_standby_work(devices, monkeypatch, reason):
    count = {"disabled": 16, "short": 3}.get(reason, 5)
    key, summary = _summary_session(devices, monkeypatch, count)
    monkeypatch.setenv("AGENT_SUMMARY_ON_STANDBY", "0" if reason == "off" else "1")
    if reason == "disabled":
        monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "0")

    def idle():
        if reason == "lost":
            devices.watch.valid.return_value = False
        return ""

    devices.run("Робот" if reason == "no chat" else "Робот, Як справи?", idle)
    summary.assert_not_called()
    assert devices.store.load_summary(*key) is None


@pytest.mark.parametrize(
    ("status", "spoken"),
    [
        ("saved", "Підсумок збережено."),
        ("partial", "Збережено частину підсумку."),
        ("skipped", "Підсумок пропущено."),
        ("failed", "Не вдалося зберегти підсумок."),
    ],
)
def test_robot_summary_exit_is_accurate_and_private(
    devices, monkeypatch, capsys, status, spoken
):
    count = 4 if status == "skipped" else 5
    answer = "private " * (1000 if status == "partial" else 1)
    key, summary = _summary_session(devices, monkeypatch, count, answer=answer)
    if status == "failed":
        summary.side_effect = AgentRequestError("private error")
    devices.run("Робот, Підсумуй \u0456 вийди", "Робот, Покажи мої факти")
    devices.camera.assert_called_once()
    assert devices.spoken == [spoken]
    captured = capsys.readouterr()
    assert f"Summary {status}" in captured.err
    assert "Registered voice operation failed." not in captured.err
    assert "private" not in str(captured)
    assert summary.call_count == int(status != "skipped")
    saved = devices.store.load_summary(*key)
    if status == "partial":
        assert saved and 0 < saved[1] < count
    elif status == "saved":
        assert saved == ("private summary", count)
    else:
        assert saved is None


def test_standby_provider_error_stays_private_and_allows_next_wake(
    devices, monkeypatch, capsys
):
    key, summary = _summary_session(devices, monkeypatch, 4)
    monkeypatch.setenv("AGENT_SUMMARY_ON_STANDBY", "1")
    summary.side_effect = RuntimeError("private transport error")

    devices.run("Робот, Q5", "", "Робот, Покажи мої факти", "")

    assert devices.spoken == ["reply", STANDBY, NO_FACTS, STANDBY]
    assert devices.store.load_summary(*key) is None
    captured = capsys.readouterr()
    assert "Summary failed" in captured.err
    assert "private" not in str(captured)
    summary.assert_called_once()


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


@pytest.fixture
def enrolled(devices, monkeypatch):
    owner = devices.known()
    (face,) = devices.store.face_references()
    payload = SpeakerVault(devices.keys).seal(owner, speaker.PIPELINE, (1.0, 0.0))
    devices.store.enroll_speaker(owner, face, speaker.PIPELINE, payload)
    factory = Mock()

    def extract(pcm):
        if pcm == b"owner":
            return (1.0, 0.0)
        if pcm == b"other":
            return (0.0, 1.0)
        raise speaker.UnclearSpeech("sensitive")

    factory.return_value.sample.side_effect = extract
    monkeypatch.setattr(speaker, "SpeakerModel", factory)
    monkeypatch.setattr(registered, "randbelow", lambda _: 372)
    return owner, factory


def test_speaker_off_refuses_enrolled_profile(devices, enrolled, monkeypatch):
    owner, factory = enrolled
    monkeypatch.setenv("AGENT_SPEAKER_VERIFICATION", "0")
    devices.run(("Робот, покажи мої факти", b"owner"))
    assert devices.spoken == [registered._VOICE_REFUSAL]
    assert not devices.store.list_sessions(owner)
    factory.assert_not_called()


@pytest.mark.parametrize("pcm", [b"other", b"overlap", b"short", None])
def test_unverified_first_request_opens_nothing(devices, enrolled, pcm, capsys):
    owner, _ = enrolled
    devices.run(("Робот, покажи мої факти", pcm))
    assert devices.spoken == [registered._VOICE_REFUSAL]
    assert not devices.store.list_sessions(owner)
    assert "sensitive" not in str(capsys.readouterr())
    devices.provider.assert_not_called()


def test_short_wake_needs_an_independent_verified_utterance(devices, enrolled):
    owner, factory = enrolled
    devices.run(("Робот", b"short"), ("Покажи мої факти", b"other"))
    assert devices.spoken == [registered._ASK_LONGER, registered._VOICE_REFUSAL]
    assert not devices.store.list_sessions(owner)
    factory.return_value.sample.assert_called_once_with(b"other")
    devices.run(("Робот", b"short"), ("Привіт, давай поговоримо", b"owner"), "")
    assert devices.spoken[-2:] == ["Привіт, Юра!", STANDBY]
    devices.provider.assert_not_called()


def test_wrong_speaker_cannot_approve_or_replace_a_command(devices, enrolled):
    owner, _ = enrolled
    devices.run(
        ("Робот, запам'ятай, що я люблю чай.", b"owner"),
        ("Підтверджую код 372", b"other"),
        "так",
    )
    assert "Підтверджую код 372" in devices.spoken[0]
    assert devices.spoken[-1] == registered._VOICE_REFUSAL
    assert not devices.store.list_memories(owner)
    devices.provider.assert_not_called()


def test_verified_approval_and_universal_stop_then_block_replay(devices, enrolled):
    owner, factory = enrolled
    devices.run(
        ("Робот, запам'ятай, що я люблю чай.", b"owner"),
        ("Підтверджую код три сім два.", b"owner"),
        ("Стоп", None),
        ("Повтори останню відповідь", b"other"),
    )
    assert devices.spoken[1:] == ["Зберіг: «я люблю чай».", registered._VOICE_REFUSAL]
    assert len(devices.store.list_memories(owner)) == 1
    assert factory.return_value.sample.call_count == 3
    devices.provider.assert_not_called()


def test_linked_voice_never_falls_back_on_model_failure(devices, enrolled):
    owner, factory = enrolled
    factory.side_effect = PreviewError("missing")
    devices.run(("Робот, покажи мої факти", b"owner"))
    assert devices.spoken == [registered._VOICE_REFUSAL]
    assert not devices.store.list_sessions(owner)


def test_voice_reference_removal_during_verification_blocks_dispatch(devices, enrolled):
    owner, factory = enrolled

    def revoke(_pcm):
        ref = devices.store.speaker_reference(owner)
        assert devices.store.remove_speaker(owner, ref)
        return (1.0, 0.0)

    factory.return_value.sample.side_effect = revoke
    devices.run(("Робот, покажи мої факти", b"owner"))
    assert devices.spoken == [registered.REFUSAL]
    assert not devices.store.list_sessions(owner)
    assert devices.store.face_references()


def test_unenrolled_face_never_compares_another_owners_voice(devices, enrolled):
    _, factory = enrolled
    other = devices.known("Оля")
    devices.run(("Робот", b"owner"), "")
    assert devices.spoken == ["Привіт, Оля!", STANDBY]
    assert devices.store.list_sessions(other)
    factory.assert_not_called()


def test_face_loss_during_matching_denies_even_the_correct_voice(devices, enrolled):
    owner, factory = enrolled

    def leave(_pcm):
        devices.watch.valid.return_value = False
        return (1.0, 0.0)

    factory.return_value.sample.side_effect = leave
    devices.run(("Робот, покажи мої факти", b"owner"))
    assert devices.spoken == [registered.REFUSAL]
    assert not devices.store.list_sessions(owner)
    devices.provider.assert_not_called()


def test_two_short_wakes_cannot_open_a_profile(devices, enrolled):
    owner, factory = enrolled
    devices.run(("Робот", b"short"), ("Робот", b"owner"))
    assert devices.spoken == [registered._ASK_LONGER, registered._VOICE_REFUSAL]
    assert not devices.store.list_sessions(owner)
    factory.return_value.sample.assert_not_called()


@pytest.mark.parametrize("words", ["Робот, Робот", "Робот, Робот, Робот", "Робот, так"])
def test_combined_wakes_and_short_approvals_never_open_chat(devices, enrolled, words):
    owner, factory = enrolled
    devices.run((words, b"owner"))
    assert devices.spoken == [registered._VOICE_REFUSAL]
    assert not devices.store.list_sessions(owner)
    devices.provider.assert_not_called()
    factory.return_value.sample.assert_not_called()


@pytest.mark.parametrize(
    "answer",
    ["Так, підтверджую, будь ласка", "Підтверджую код 371", "Підтверджую код 372?"],
)
def test_stale_or_uncertain_approval_cannot_write(devices, enrolled, answer):
    owner, _ = enrolled
    devices.run(
        ("Робот, запам'ятай, що я люблю чай.", b"owner"),
        (answer, b"owner"),
    )
    assert "Підтверджую код 372" in devices.spoken[0]
    assert not devices.store.list_memories(owner)
    assert devices.spoken[-1] == registered._VOICE_REFUSAL
    devices.provider.assert_not_called()


@pytest.mark.parametrize(
    "reply",
    [
        "Підтверджую код 372",
        "Підтверджую. Код 372",
        "Підтверджую: код 372",
        "Підтверджую — код три сім два",
    ],
)
def test_old_code_outside_a_prompt_is_never_a_chat_turn(devices, enrolled, reply):
    owner, _ = enrolled
    devices.run((f"Робот, {reply}", b"owner"))
    assert not devices.store.list_sessions(owner)
    devices.provider.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_disabled_or_missing_detector_avoids_inference(devices, monkeypatch, enabled):
    _configure(monkeypatch)
    devices.known()
    monkeypatch.setenv("AGENT_OBJECT_RECOGNITION", "1" if enabled else "0")
    monkeypatch.setattr(registered.ObjectReader, "available", lambda _: not enabled)
    look = Mock(side_effect=AssertionError)
    monkeypatch.setattr(registered.ObjectReader, "ask", look)
    devices.run("Робот, що це?", "")
    assert devices.spoken == [objects_runtime.UNAVAILABLE, STANDBY]
    look.assert_not_called()
    devices.provider.assert_not_called()


def test_registered_object_questions_are_local_and_never_replay(devices, monkeypatch):
    _configure(monkeypatch)
    owner = devices.known()
    look = Mock(side_effect=[Observation(name, name) for name in ("телефон", "чашка")])
    monkeypatch.setattr(registered.ObjectReader, "ask", look)
    devices.run(
        "Що це?",
        "Робот, скажи, будь ласка, що це?",
        "А зараз?",
        "Повтори",
        "",
    )
    assert devices.spoken == ["телефон", "чашка", "Ще немає відповіді.", STANDBY]
    assert [call.args[:2] for call in look.call_args_list] == [
        (devices.watch, False),
        (devices.watch, False),
    ]
    ((session, _),) = devices.store.list_sessions(owner)
    assert devices.store.turn_count(owner, session) == 0
    assert not devices.store.list_memories(owner)
    assert devices.store.load_draft(owner, session) is None
    devices.provider.assert_not_called()


def test_hand_recheck_needs_verified_speech(devices, enrolled, monkeypatch):
    look = Mock(return_value=Observation("відповідь"))
    monkeypatch.setattr(registered.ObjectReader, "ask", look)
    devices.run(
        ("Робот, що в мене в руці?", b"owner"),
        ("А зараз подивись ще раз, будь ласка", b"owner"),
        ("А зараз, що я показую?", b"owner"),
        ("Що я зараз тримаю?", b"other"),
    )
    assert [call.args[1] for call in look.call_args_list] == [True, True, False]
    assert devices.spoken[-1] == registered._VOICE_REFUSAL
    devices.provider.assert_not_called()


def test_no_visual_reply_after_loss_or_on_a_new_wake(devices, monkeypatch):
    devices.known()

    def lose_face(*_):
        devices.watch.valid.return_value = False
        return Observation("телефон", "телефон")

    def resume(_seconds):
        devices.watch.valid.return_value = True
        return True

    devices.watch.resume.side_effect = resume
    look = Mock(side_effect=lose_face)
    monkeypatch.setattr(registered.ObjectReader, "ask", look)
    devices.run("Робот, що в мене у руці?", "Повтори", "", "Робот, повтори", "")
    assert devices.spoken == ["Ще немає відповіді.", STANDBY] * 2
    look.assert_called_once()
    devices.provider.assert_not_called()


def test_model_guess_cannot_replace_a_local_observation(devices, monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setenv("AGENT_SESSION_MAX_REQUESTS", "5")
    owner = devices.known()
    devices.provider.side_effect = None
    devices.provider.return_value = ModelReply("телефон", [], [], UsageCounts(1, 2, 3))
    look = Mock()
    monkeypatch.setattr(registered.ObjectReader, "ask", look)
    devices.run("Робот, можеш визначити, що я тримаю?", "Повтори", "")
    assert "телефон" not in devices.spoken
    look.assert_not_called()
    ((session, _),) = devices.store.list_sessions(owner)
    assert devices.store.session_usage(owner, session) == (1, 2, 3)
    assert devices.store.turn_count(owner, session) == 0


def test_noise_during_object_cue_does_not_cancel_observation(devices, monkeypatch):
    devices.known()
    capture = devices.voice.capture
    capture.score = lambda audio: float(audio.any())

    def observe(_reader, _watch, _held, check, cue):
        cue()
        for value in [5000] * 12 + [0] * 20:
            capture.process(time.monotonic(), value.to_bytes(2, "little") * FRAME)
        check()
        return Observation("книга", "книга")

    monkeypatch.setattr(registered.ObjectReader, "ask", observe)
    devices.run("Робот, подивись, що в моїй руці?", "")
    assert devices.spoken[-2:] == ["книга", STANDBY]
    assert capture.stats.clips == 0
    devices.provider.assert_not_called()


@pytest.mark.parametrize("code", ["371", "372"])
def test_named_item_needs_owner_approval(devices, enrolled, monkeypatch, code):
    owner, _ = enrolled
    monkeypatch.setenv("AGENT_MODE", "robot")
    look = Mock(return_value=Observation("Схоже, це телефон.", "телефон"))
    monkeypatch.setattr(registered.ObjectReader, "ask", look)
    devices.run(
        ("Робот, дивись, що я купив сьогодні", b"owner"),
        ("Так, це iPhone. Запам’ятай, що я його купив.", b"owner"),
        (f"Підтверджую код {code}", b"owner"),
        "",
        registered=False,
    )
    assert "iPhone — я його купив" in devices.spoken[1]
    assert "Підтверджую код 372" in devices.spoken[1]
    look.assert_called_once()
    expected = ["iPhone — я його купив"] if code == "372" else []
    assert [row[1] for row in devices.store.list_memories(owner)] == expected
    devices.provider.assert_not_called()


_REQUEST = "Робот, запам'ятай мій голос"
_CONSENT = ("Так", b"consent")
_SAMPLES = [(text, b"owner") for text in speaker_enrollment.PHRASES]
_CODE = ("Підтверджую код три сім два", b"owner")


@pytest.fixture
def setup_voice(monkeypatch):
    def sample(pcm):
        if pcm == b"owner":
            return (1.0, 0.0)
        if pcm == b"other":
            return (0.0, 1.0)
        raise speaker.UnclearSpeech("private")

    factory = Mock()
    factory.return_value.sample.side_effect = sample
    monkeypatch.setattr(speaker_enrollment, "installed", lambda: True)
    monkeypatch.setattr(speaker, "SpeakerModel", factory)
    monkeypatch.setattr(registered, "randbelow", lambda _: 372)
    return factory


def test_new_face_gets_one_optional_offer_and_can_decline(devices, setup_voice):
    devices.run(
        "Робот",
        "Так",
        "Юра",
        "Так",
        ("Ні", b"decline"),
        "Покажи мої факти",
        "",
        "Робот, покажи мої факти",
        "",
    )
    ((owner, _, _),) = devices.store.face_references()
    assert devices.store.speaker_reference(owner) is None
    assert sum("шаблон голосу" in text for text in devices.spoken) == 1
    assert devices.spoken.count(NO_FACTS) == 2
    setup_voice.assert_not_called()
    devices.provider.assert_not_called()


def test_new_face_can_enroll_voice_and_reject_next_speaker(devices, setup_voice):
    devices.run(
        "Робот",
        "Так",
        "Юра",
        "Так",
        _CONSENT,
        *_SAMPLES,
        _CODE,
        ("Покажи мої факти", b"other"),
    )
    ((owner, _, _),) = devices.store.face_references()
    assert devices.store.speaker_reference(owner)
    assert devices.spoken[-1] == registered._VOICE_REFUSAL
    assert setup_voice.return_value.sample.call_count == 5
    devices.provider.assert_not_called()


def test_spoken_setup_continues_same_session_and_guards_wakes(
    devices, setup_voice, capsys
):
    owner = devices.known()
    devices.run(
        "Робот",
        "Зареєструй мій голос",
        _CONSENT,
        *_SAMPLES,
        _CODE,
        ("Повтори останню відповідь", b"owner"),
        ("Запам'ятай, що я люблю чай", b"owner"),
        _CODE,
        "",
        ("Робот, покажи мої факти", b"other"),
    )
    ref = devices.store.speaker_reference(owner)
    assert ref[0] == speaker.PIPELINE
    assert SpeakerVault(devices.keys).open(owner, *ref) == (1.0, 0.0)
    assert devices.spoken.count("Ще немає відповіді.") == 1
    assert sum("Підтверджую код 372" in text for text in devices.spoken) == 2
    assert devices.spoken[-1] == registered._VOICE_REFUSAL
    assert [row[1] for row in devices.store.list_memories(owner)] == ["я люблю чай"]
    ((session, _),) = devices.store.list_sessions(owner)
    assert devices.store.turn_count(owner, session) == 0
    assert devices.store.load_draft(owner, session) is None
    assert devices.voice.take_sample() is None
    assert devices.camera.call_count == 2
    setup_voice.assert_called_once()
    devices.provider.assert_not_called()
    output = str(capsys.readouterr())
    assert all(text not in output for text, _ in [*_SAMPLES, _CODE])


@pytest.mark.parametrize(
    "answer",
    [("Ні", b"owner"), ("Так?", b"owner"), ("Так", None), "Стоп", ""],
)
def test_only_separate_fresh_consent_allows_sampling(devices, setup_voice, answer):
    owner = devices.known()
    devices.run(_REQUEST, answer, "Покажи мої факти", "")
    assert devices.store.speaker_reference(owner) is None
    assert NO_FACTS in devices.spoken
    assert not devices.store.list_memories(owner)
    setup_voice.assert_not_called()
    devices.provider.assert_not_called()


@pytest.mark.parametrize(
    "replies",
    [
        [("Стоп", b"owner")],
        [(_SAMPLES[0][0] + " Стоп!", b"owner")],
        [("Ні, " + _SAMPLES[0][0], b"owner")],
        [("Можемо поговорити про інше?", b"owner")],
        [(_SAMPLES[0][0], b"overlap")],
        [(_SAMPLES[0][0], None)],
        [_SAMPLES[0], ""],
        [*_SAMPLES[:2], (_SAMPLES[2][0], b"other")],
        [*_SAMPLES, ("Підтверджую код 371", b"owner")],
        [*_SAMPLES, (_CODE[0], b"other")],
        [*_SAMPLES, ("Так", b"owner")],
    ],
)
def test_unusable_samples_or_confirmation_leave_no_voice(devices, setup_voice, replies):
    owner = devices.known()
    devices.run(_REQUEST, _CONSENT, *replies, "Повтори", "")
    assert devices.store.speaker_reference(owner) is None
    assert devices.voice.take_sample() is None
    if len(replies) == 1 and "Стоп" in replies[0][0]:
        setup_voice.return_value.sample.assert_not_called()
    assert devices.spoken[-2] == "Ще немає відповіді."
    assert not devices.store.list_memories(owner)
    devices.provider.assert_not_called()


@pytest.mark.parametrize("reason", ["early", "interrupt", "other-face", "lost"])
def test_interrupted_setup_releases_samples(devices, setup_voice, reason):
    owner = devices.known()

    def invalid():
        if reason == "early":
            devices.voice.capture.received = 0
        elif reason == "interrupt":
            raise Interrupted
        elif reason == "other-face":
            devices.watch.owner = "other"
        else:
            devices.watch.valid.return_value = False
        devices.voice._sample = b"owner"
        return _SAMPLES[1][0]

    devices.run(_REQUEST, _CONSENT, _SAMPLES[0], invalid, "")
    assert devices.store.speaker_reference(owner) is None
    assert setup_voice.return_value.sample.call_count == 1
    assert devices.voice.take_sample() is None
    devices.provider.assert_not_called()


@pytest.mark.parametrize("failure", ["late-loss", "write", "concurrent"])
def test_spoken_setup_rechecks_access_at_commit(
    devices, setup_voice, monkeypatch, failure
):
    owner = devices.known()
    insert = ConversationStore.enroll_speaker
    existing = SpeakerVault(devices.keys).seal(owner, speaker.PIPELINE, (0.0, 1.0))

    def race(store, user, face, pipeline, payload):
        if failure == "write":
            raise StorageError("disk full")
        if failure == "concurrent":
            insert(devices.store, user, face, pipeline, existing)
        else:
            # This connection can see its own insert before SQLite commits it.
            devices.watch.valid.side_effect = lambda: not store.speaker_reference(user)
        insert(store, user, face, pipeline, payload)

    monkeypatch.setattr(ConversationStore, "enroll_speaker", race)
    devices.run(_REQUEST, _CONSENT, *_SAMPLES, _CODE, "")
    expected = (speaker.PIPELINE, existing) if failure == "concurrent" else None
    assert devices.store.speaker_reference(owner) == expected
    assert not any(text.startswith("Голос збережено") for text in devices.spoken)
    devices.provider.assert_not_called()


@pytest.mark.parametrize("enabled", [False, True])
def test_no_voice_setup_when_disabled_or_missing(devices, monkeypatch, enabled):
    owner = devices.known()
    monkeypatch.setenv("AGENT_SPEAKER_VERIFICATION", "1" if enabled else "0")
    monkeypatch.setattr(speaker_enrollment, "installed", lambda: not enabled)
    factory = Mock(side_effect=AssertionError)
    monkeypatch.setattr(speaker, "SpeakerModel", factory)
    devices.run(_REQUEST, "Покажи мої факти", "")
    assert devices.store.speaker_reference(owner) is None
    assert devices.spoken[1] == NO_FACTS
    factory.assert_not_called()
    devices.provider.assert_not_called()


def test_existing_voice_cannot_be_replaced_in_conversation(devices, enrolled):
    owner, factory = enrolled
    existing = devices.store.speaker_reference(owner)
    devices.run((_REQUEST, b"owner"), "")
    assert devices.store.speaker_reference(owner) == existing
    assert "уже зареєстровано" in devices.spoken[0]
    factory.return_value.sample.assert_called_once_with(b"owner")
    devices.provider.assert_not_called()


def test_late_samples_never_reach_chat(devices, setup_voice, monkeypatch):
    _configure(monkeypatch)
    owner = devices.known()
    devices.run(_REQUEST, _CONSENT, "", *_SAMPLES, _CODE, "Покажи мої факти", "")
    assert NO_FACTS in devices.spoken
    assert devices.store.speaker_reference(owner) is None
    ((session, _),) = devices.store.list_sessions(owner)
    assert devices.store.turn_count(owner, session) == 0
    assert devices.store.load_draft(owner, session) is None
    setup_voice.return_value.sample.assert_not_called()
    devices.provider.assert_not_called()


def test_robot_local_neck_commands_before_chat_and_silent_stop(devices, monkeypatch):
    devices.known()
    monkeypatch.setenv("AGENT_NECK_PORT", "/dev/ttyAMA4")
    link = Mock(failed=False, sent=time.monotonic())
    devices.watch.neck_target.side_effect = lambda: (
        time.monotonic(),
        Box(0.4, 0.4, 0.6, 0.6),
    )
    connect_neck = Mock(return_value=nullcontext(link))
    monkeypatch.setattr(cli, "neck_session", connect_neck)
    devices.run(
        "Робот, поверни голову в ліво.",
        "Подивись праворуч, будь ласка.",
        "Підніми голову",
        "Подивися вниз",
        "Дивись прямо",
        "Стоп!",
        "Поглянь на мене",
        "",
    )
    assert devices.camera.call_args.args[0] == 2
    assert connect_neck.call_args.args[0] == "/dev/ttyAMA4"
    actions = [c.args for c in link.send.call_args_list if c.args != ("H",)]
    assert actions == [
        ("M", -100, 0),
        ("M", 100, 0),
        ("M", 0, -100),
        ("M", 0, 100),
        ("C",),
        ("S",),
        ("S",),
        ("S",),
    ]
    devices.provider.assert_not_called()


def test_disabled_neck_stays_local_and_hand_request_uses_pose(devices, monkeypatch):
    devices.known()
    look = Mock(return_value=Observation("телефон", "телефон"))
    monkeypatch.setattr(registered.ObjectReader, "ask", look)
    devices.run("Робот, подивись вгору", "Поглянь на те, що я тримаю", "")
    assert "недоступне" in devices.spoken[0]
    assert look.call_args.args[:2] == (devices.watch, True)
    devices.provider.assert_not_called()


def test_unverified_stop_halts_neck(devices, enrolled, monkeypatch):
    link = Mock(failed=False, sent=time.monotonic())
    devices.watch.neck_target.return_value = (time.monotonic(), Box(0.4, 0.4, 0.6, 0.6))
    monkeypatch.setattr(cli, "neck_session", lambda *_: nullcontext(link))
    devices.run(("Робот, поверни голову ліворуч", b"owner"), ("Зупини рух", None), "")
    actions = [c.args for c in link.send.call_args_list if c.args != ("H",)]
    assert actions == [("M", -100, 0), ("S",), ("S",)]
    devices.provider.assert_not_called()


@pytest.mark.parametrize("reply", ["Стоп", "Привіт", None])
def test_neck_holds_from_last_audio_frame_through_stop_decision(monkeypatch, reply):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    monkeypatch.setattr(neck, "monotonic", sim.monotonic)
    link = Mock(failed=False, sent=sim.now)
    watch = Mock(owner="speaker")
    watch.neck_target.side_effect = lambda: (sim.now, Box(0.8, 0.4, 0.9, 0.6))
    head = neck.Neck(link, watch, sim.capture)
    room.check_stop = partial(registered._check_stop, "Робот", neck=head)

    # Schedule the tracking worker exactly between clip delivery and decoding.
    def show(state):
        if state == Eye.PROCESSING:
            head._tick()

    def recognize(_pcm):
        head._tick()
        if reply is None:
            raise TranscriptionError("failed")
        return reply

    room.eyes = show
    sim.talk(sim.now + 0.1, 0.5)
    if reply == "Стоп":
        with pytest.raises(registered._Stop):
            room.listen_once(3, recognize=recognize)
    elif reply is None:
        with pytest.raises(TranscriptionError):
            room.listen_once(3, recognize=recognize)
    else:
        assert room.listen_once(3, recognize=recognize) == reply
    assert not sim.capture.transcribing
    assert all(c.args[0] != "M" for c in link.send.call_args_list)
    sim.sleep(0.2)
    head._tick()
    assert all(c.args[0] != "M" for c in link.send.call_args_list)
    sim.sleep(0.25)
    head._tick()
    moves = [c.args for c in link.send.call_args_list if c.args[0] == "M"]
    assert moves == ([] if reply == "Стоп" else [("M", 100, 0)])


@pytest.mark.parametrize("with_neck", [True, False])
def test_presented_and_held_items_only_direct_the_eyes(devices, monkeypatch, with_neck):
    devices.voice.eyes = Mock()
    devices.known()
    link = Mock(failed=False, sent=time.monotonic())
    devices.watch.neck_target.side_effect = lambda: (
        time.monotonic(),
        Box(0.4, 0.4, 0.6, 0.6),
    )
    port = link if with_neck else None
    monkeypatch.setattr(cli, "neck_session", lambda *_: nullcontext(port))

    def observe(_reader, watch, held, check, cue):
        check()
        if with_neck:
            link.send.assert_any_call("S")
        box = Box(0.4, 0.8, 0.6, 0.9) if held else Box(0.55, 0.4, 0.7, 0.6)
        return Observation("книга", "книга", (time.monotonic(), box))

    monkeypatch.setattr(registered.ObjectReader, "ask", observe)
    devices.run("Робот, що це?", "Що в мене в руках?", "")
    assert all(c.args[0] != "M" for c in link.send.call_args_list)
    devices.voice.eyes.gaze.assert_any_call(0.5, 0.0)
    devices.voice.eyes.gaze.assert_any_call(0.0, 1.0)
    devices.voice.eyes.gaze.assert_called_with(0.0, 0.0)
    assert devices.spoken == ["книга", "книга", STANDBY]
    devices.provider.assert_not_called()


@pytest.fixture
def neck_link(devices, monkeypatch):
    link = Mock(failed=False, sent=time.monotonic())
    devices.watch.neck_target.side_effect = lambda: (
        time.monotonic(),
        Box(0.4, 0.4, 0.6, 0.6),
    )
    monkeypatch.setattr(cli, "neck_session", lambda *_: nullcontext(link))
    return link


def _check_halt(link):
    def before_standby():
        link.send.assert_any_call("S")
        return None

    return before_standby


def test_stop_while_listening_during_voice_setup_halts_neck(
    devices, setup_voice, cloud, neck_link
):
    owner = devices.known()
    cloud.remote.return_value = Result("Запам'ятай мій голос", "ok")
    cloud.run(b"wake", b"consent", b"command", b"stop", _check_halt(neck_link))
    assert devices.store.speaker_reference(owner) is None
    assert cloud.uploads == [b"command"]
    assert devices.voice.check_stop is None
    assert not cloud.capture.transcribing
    devices.provider.assert_not_called()


def test_stop_at_the_cloud_consent_prompt_holds_the_neck(devices, cloud, neck_link):
    devices.known()
    cloud.run(b"wake", b"stop", _check_halt(neck_link))
    assert cloud.uploads == []
    devices.provider.assert_not_called()


class SpeechRoutes:
    """Feed completed clips through the real duplex listener and CLI."""

    def __init__(self, devices):
        self.capture = devices.voice.capture
        devices.voice.engine = cli.LocalVoice.return_value
        self.whisper = devices.voice.engine.transcribe_pcm
        self.transcripts = {
            b"wake": "Робот",
            b"consent": "Так, дозволяю хмарне розпізнавання.",
            b"no": "Ні",
            b"unsure": "Так?",
            b"stop": "Стоп",
            b"approve": "Так",
            b"withdraw": "Робот, тільки локально",
        }
        self.whisper.side_effect = lambda pcm, prompt="": self.transcripts[pcm]
        self.remote = Mock(return_value=Result("Яка погода у Львові?", "STT complete"))

    @property
    def uploads(self):
        return [call.args[0] for call in self.remote.call_args_list]

    @property
    def local(self):
        return [call.args[0] for call in self.whisper.call_args_list]

    def run(self, *clips, pi=False):
        script = iter(clips)

        def next_clip(_timeout, *, for_transcription=False):
            try:
                clip = next(script)
            except StopIteration as exc:
                raise KeyboardInterrupt from exc
            self.capture.received = time.monotonic()
            pcm = clip() if callable(clip) else clip
            self.capture.transcribing = for_transcription and bool(pcm)
            return pcm

        self.capture.next_clip = next_clip
        cli.main(pi=pi)
        assert self.capture.permitted is None
        assert self.capture.poll_access is None


@pytest.fixture
def cloud(devices, monkeypatch):
    _configure(monkeypatch)
    monkeypatch.setenv("AGENT_MODE", "robot")
    monkeypatch.setenv("AGENT_STT_PROVIDER", "openai")
    routes = SpeechRoutes(devices)
    monkeypatch.setattr(CloudSTT, "transcribe", routes.remote)
    devices.provider.side_effect = None
    turn = [
        ModelRequest(parts=[UserPromptPart("question")]),
        ModelResponse(parts=[TextPart("answer")]),
    ]
    usage = UsageCounts(1, 5, 3)
    devices.provider.return_value = ModelReply("answer", turn, turn, usage)
    return routes


@pytest.mark.parametrize("pi", [True, False])
def test_same_robot_flow_with_platform_camera(devices, cloud, monkeypatch, pi):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    backend = "rpicam" if pi else "opencv"
    monkeypatch.setenv("AGENT_CAMERA_BACKEND", backend)
    monkeypatch.setattr("robot_agent.face_watch.shutil.which", lambda exe: exe)
    cloud.remote.side_effect = [
        Result("Юра", "ok"),
        Result("Яка погода?", "ok"),
        Result("", "offline", fallback=True),
    ]
    cloud.transcripts[b"fallback"] = "Покажи мої факти"
    cloud.run(b"wake", b"name", b"request", b"fallback", None, pi=pi)
    devices.camera.assert_called_once_with(2, {}, backend=backend)
    assert cloud.uploads == [b"name", b"request", b"fallback"]
    assert cloud.local == [b"wake", b"fallback"]
    assert devices.spoken[-4:] == ["Привіт, Юра!", "answer", NO_FACTS, STANDBY]
    devices.provider.assert_called_once()


@pytest.mark.parametrize("clip", [b"owner", b"other"])
def test_first_full_request_after_wake_checks_speaker_before_cloud(
    devices, enrolled, cloud, monkeypatch, clip
):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    cloud.transcripts[b"other"] = "Чужий запит"
    cloud.run(b"wake", clip, None)
    assert sum("Опен Ей Ай" in line for line in devices.spoken) == 1
    assert cloud.local == ([b"wake"] if clip == b"owner" else [b"wake", clip])
    if clip == b"owner":
        assert cloud.uploads == [clip]
        devices.provider.assert_called_once()
    else:
        assert cloud.uploads == []
        assert devices.spoken[-1] == registered._VOICE_REFUSAL
        devices.provider.assert_not_called()


def test_failed_recognizers_do_not_report_identity_loss(devices, cloud, monkeypatch):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    devices.known()
    cloud.remote.return_value = Result("", "timeout", fallback=True)
    error = TranscriptionError("private")
    cloud.whisper.side_effect = ["Робот", error, error, error]
    cloud.run(b"wake", b"one", b"two", b"three")
    assert cloud.uploads == [b"one", b"two", b"three"]
    assert cloud.local == [b"wake", *cloud.uploads]
    assert "розібрати мовлення" in devices.spoken[-1]
    assert registered.REFUSAL not in devices.spoken
    devices.provider.assert_not_called()


def test_default_cloud_announces_before_each_wake_upload(devices, cloud, monkeypatch):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    owner = devices.known()
    notices = []

    def recognize(pcm, _allowed):
        notices.append(sum("Опен Ей Ай" in line for line in devices.spoken))
        return Result(
            {
                b"question": "Яка погода?",
                b"save": "Запам'ятай, що я люблю чай.",
                b"disable": "Тільки локально.",
            }[pcm],
            "ok",
        )

    cloud.remote.side_effect = recognize
    cloud.transcripts[b"private"] = "Як справи?"
    cloud.run(
        b"wake",
        b"question",
        b"save",
        b"disable",
        b"private",
        None,
        b"wake",
        b"question",
        None,
    )
    assert notices == [1, 1, 1, 2]
    assert cloud.uploads == [b"question", b"save", b"disable", b"question"]
    assert cloud.local == [b"wake", b"private", b"wake"]
    assert [row[1] for row in devices.store.list_memories(owner)] == ["я люблю чай"]
    assert devices.provider.call_count == 3


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize(
    "wake", ["Робот, тільки локально", "робот кілька локально", "Робот, вимкних мару."]
)
def test_local_wake_blocks_all_uploads(devices, cloud, monkeypatch, known, wake):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    cloud.transcripts[b"withdraw"] = wake
    if known:
        devices.known()
    cloud.transcripts.update({b"name": "Юра", b"question": "Як справи?"})
    clips = [b"question"] if known else [b"name", b"question"]
    cloud.run(b"withdraw", *clips, None)
    assert cloud.uploads == []
    assert cloud.local == [b"withdraw", *clips]
    assert len(devices.store.face_references()) == 1
    devices.provider.assert_called_once()
    assert devices.provider.call_args.args[2].text == "Як справи?"


def test_default_overlap_cannot_trigger_an_immediate_write(devices, cloud, monkeypatch):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    owner = devices.known()
    cloud.transcripts[b"command"] = "Запам'ятай, що я люблю чай."

    def early_command():
        cloud.capture.gate.audible_until = cloud.capture.received
        return b"command"

    cloud.run(b"wake", early_command, None)
    assert cloud.uploads == []
    assert not devices.store.list_memories(owner)
    devices.provider.assert_not_called()


def test_default_cloud_profile_asks_only_for_a_name(
    devices, setup_voice, cloud, monkeypatch
):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")

    def name():
        assert any("Опен Ей Ай" in line for line in devices.spoken)
        assert "ім'я" in devices.spoken[-1] or "називати" in devices.spoken[-1]
        return b"name"

    cloud.remote.side_effect = [
        Result("Мене звати Юра.", "ok"),
        Result("Як справи?", "ok"),
    ]
    cloud.run(b"wake", name, b"question", None)
    ((owner, _, _),) = devices.store.face_references()
    assert devices.store.speaker_reference(owner) is None
    assert cloud.uploads == [b"name", b"question"]
    assert cloud.local == [b"wake"]
    assert "Привіт, Юра!" in devices.spoken
    assert all("шаблон голосу" not in line for line in devices.spoken)
    setup_voice.assert_not_called()
    devices.provider.assert_called_once()
    assert devices.provider.call_args.args[2].text == "Як справи?"


@pytest.mark.parametrize("answers", [("Ні.",), ("Стоп",), ("Юрій?", "Так."), ("", "")])
def test_default_profile_needs_a_clear_name(devices, cloud, monkeypatch, answers):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    cloud.remote.side_effect = [Result(answer, "ok") for answer in answers]
    cloud.run(b"wake", *(b"name" for _ in answers))
    assert cloud.uploads == [b"name"] * len(answers)
    assert not devices.store.list_users()
    devices.watch.samples.assert_not_called()
    devices.provider.assert_not_called()


def test_default_opt_out_at_name_prompt_continues_locally(devices, cloud, monkeypatch):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    cloud.remote.return_value = Result("Тільки локально", "ok")
    cloud.transcripts.update({b"name": "Юра", b"question": "Як справи?"})
    cloud.run(b"wake", b"disable", b"name", b"question", None)
    assert cloud.uploads == [b"disable"]
    assert cloud.local == [b"wake", b"name", b"question"]
    assert len(devices.store.face_references()) == 1
    assert "Привіт, Юра!" in devices.spoken
    devices.provider.assert_called_once()


def test_local_profile_with_confirmations_off_needs_only_a_name(
    devices, setup_voice, cloud, monkeypatch
):
    monkeypatch.setenv("AGENT_VOICE_CONFIRMATIONS", "0")
    monkeypatch.setenv("AGENT_STT_PROVIDER", "local")
    cloud.whisper.side_effect = ["Робот", "Юра", "Покажи мої факти"]
    cloud.run(b"wake", b"name", b"facts", None)
    assert cloud.uploads == []
    assert cloud.local == [b"wake", b"name", b"facts"]
    assert len(devices.store.face_references()) == 1
    assert devices.spoken[-3:] == ["Привіт, Юра!", NO_FACTS, STANDBY]
    setup_voice.assert_not_called()
    devices.provider.assert_not_called()


@pytest.mark.parametrize("code", ["372", "371"])
def test_default_explicit_voice_setup_needs_local_samples_and_a_matching_code(
    devices, setup_voice, cloud, monkeypatch, code
):
    monkeypatch.delenv("AGENT_VOICE_CONFIRMATIONS")
    owner = devices.known()
    cloud.remote.return_value = Result("Запам'ятай мій голос", "ok")
    cloud.whisper.side_effect = [
        "Робот",
        *speaker_enrollment.PHRASES,
        f"Підтверджую код {code}",
    ]
    cloud.run(b"wake", b"command", *(pcm for _, pcm in _SAMPLES), b"owner", None)
    assert cloud.uploads == [b"command"]
    assert cloud.local == [b"wake", *(pcm for _, pcm in _SAMPLES), b"owner"]
    assert any("Підтверджую код 372" in line for line in devices.spoken)
    assert bool(devices.store.speaker_reference(owner)) == (code == "372")
    devices.provider.assert_not_called()


@pytest.mark.parametrize("timeout", [False, True])
def test_cloud_or_same_clip_fallback_dispatched_once(devices, cloud, timeout):
    owner = devices.known()
    if timeout:
        cloud.remote.return_value = Result("", "timeout", fallback=True)
        cloud.transcripts[b"question"] = "Яка погода у Льоні?"
    cloud.run(b"wake", b"consent", b"question", None)
    assert cloud.uploads == [b"question"]
    assert cloud.local == [b"wake", b"consent"] + ([b"question"] if timeout else [])
    assert not cloud.remote.call_args.args[1]()
    devices.provider.assert_called_once()
    expected = "Яка погода у Льоні?" if timeout else "Яка погода у Львові?"
    assert devices.provider.call_args.args[2].text == expected
    ((session, _),) = devices.store.list_sessions(owner)
    assert devices.store.turn_count(owner, session) == 1
    assert devices.spoken.count("answer") == 1


@pytest.mark.parametrize("text", ["", "Підтверджую код 372"])
def test_cloud_empty_or_delayed_approval_cannot_start_chat(devices, cloud, text):
    devices.known()
    cloud.remote.return_value = Result(text, "ok")
    cloud.run(b"wake", b"consent", b"question", None)
    assert cloud.uploads == [b"question"]
    assert cloud.local == [b"wake", b"consent"]
    devices.provider.assert_not_called()


def test_empty_cloud_results_keep_listening_without_a_refusal(devices, cloud):
    devices.known()
    silence = Result("", "no transcript")
    cloud.remote.side_effect = [silence, silence, silence, Result("Яка погода?", "ok")]
    cloud.run(b"wake", b"consent", b"noise", b"noise", b"noise", b"question", None)
    assert cloud.uploads == [b"noise", b"noise", b"noise", b"question"]
    assert cloud.local == [b"wake", b"consent"]
    assert registered.REFUSAL not in devices.spoken
    assert NOT_HEARD not in devices.spoken
    devices.provider.assert_called_once()
    assert devices.provider.call_args.args[2].text == "Яка погода?"


def test_cloud_first_for_new_face_and_followup_without_reasking(devices, cloud):
    cloud.remote.side_effect = [
        Result("Так.", "ok"),
        Result("Мене звати Юра.", "ok"),
        Result("Так, погоджуюся.", "ok"),
        Result("Яка погода?", "ok"),
    ]
    cloud.run(b"wake", b"consent", b"create", b"name", b"confirm", b"question", None)
    assert cloud.uploads == [b"create", b"name", b"confirm", b"question"]
    assert cloud.local == [b"wake", b"consent"]
    assert "Привіт, Юра!" in devices.spoken
    assert len(devices.store.face_references()) == 1
    devices.provider.assert_called_once()
    assert devices.provider.call_args.args[2].text == "Яка погода?"


@pytest.mark.parametrize("reply", [b"no", b"unsure", None])
def test_cloud_requires_separate_fresh_recognized_consent(devices, cloud, reply):
    devices.known()
    cloud.transcripts[b"question"] = "Де мій чай?"
    cloud.run(b"wake", reply, b"question", None)
    assert cloud.uploads == []
    assert cloud.local == [b"wake", *([reply] if reply else []), b"question"]
    devices.provider.assert_called_once()
    assert devices.spoken.count("answer") == 1


def test_refusing_cloud_still_allows_local_face_registration(devices, cloud):
    cloud.whisper.side_effect = ["Робот", "Ні", "Так", "Юра", "Так", "Яка погода?"]
    cloud.run(b"wake", b"no", b"create", b"name", b"confirm", b"question", None)
    assert cloud.uploads == []
    assert cloud.local == [b"wake", b"no", b"create", b"name", b"confirm", b"question"]
    assert "Привіт, Юра!" in devices.spoken
    devices.provider.assert_called_once()


@pytest.mark.parametrize("unclear", ["", "Так?"])
def test_cloud_unclear_consent_gets_a_fresh_reply(devices, cloud, unclear):
    cloud.remote.side_effect = [Result(unclear, "no transcript"), Result("Ні.", "ok")]
    cloud.run(b"wake", b"consent", b"unclear", b"decline")
    assert cloud.uploads == [b"unclear", b"decline"]
    assert cloud.local == [b"wake", b"consent"]
    assert "профіль не створюю" in devices.spoken[-1]
    devices.watch.samples.assert_not_called()
    assert not devices.store.list_users()
    devices.provider.assert_not_called()


@pytest.mark.parametrize("timing", ["early", "late", "echo"])
def test_face_setup_rejects_unsafe_audio_before_upload(devices, cloud, timing):
    def unsafe():
        if timing == "echo":
            # The clip started in the room tail.
            cloud.capture.gate.audible_until = cloud.capture.received
        elif timing == "early":
            cloud.capture.received = 0
        else:
            cloud.capture.received += registered.CONFIRM_SECONDS + 1
        return b"approve"

    cloud.remote.return_value = Result("Ні", "ok")
    cloud.run(b"wake", b"consent", unsafe, b"decline")
    assert cloud.uploads == [b"decline"]
    assert "профіль не створюю" in devices.spoken[-1]
    devices.watch.samples.assert_not_called()
    assert not devices.store.list_users()


def test_face_setup_falls_back_on_a_single_failed_answer(devices, cloud):
    cloud.remote.side_effect = [
        Result("", "timeout", fallback=True),
        Result("Юра", "ok"),
        Result("Так", "ok"),
    ]
    cloud.transcripts[b"create"] = "Так"
    cloud.run(b"wake", b"consent", b"create", b"name", b"confirm", None)
    assert cloud.uploads == [b"create", b"name", b"confirm"]
    assert cloud.local == [b"wake", b"consent", b"create"]
    assert "Привіт, Юра!" in devices.spoken
    devices.provider.assert_not_called()


def test_cloud_opt_out_during_face_setup_cancels_registration(devices, cloud):
    cloud.remote.side_effect = [Result("Так", "ok"), Result("Тільки локально", "ok")]
    cloud.run(b"wake", b"consent", b"create", b"withdraw")
    assert cloud.uploads == [b"create", b"withdraw"]
    assert cloud.local == [b"wake", b"consent"]
    assert "Хмарне розпізнавання вимкнено" in devices.spoken[-1]
    devices.watch.samples.assert_not_called()
    assert not devices.store.list_users()
    devices.provider.assert_not_called()


def test_cloud_commands_require_local_approval_and_respect_opt_out(devices, cloud):
    owner = devices.known()
    cloud.remote.side_effect = [
        Result("Стоп", "ok"),
        Result("Запам'ятай, що я люблю чай.", "ok"),
        Result("Тільки локально", "ok"),
    ]
    cloud.transcripts[b"question"] = "Де мій чай?"
    cloud.run(
        b"wake",
        b"consent",
        b"stop",
        b"command",
        b"approve",
        b"disable",
        b"question",
        None,
    )
    assert cloud.uploads == [b"stop", b"command", b"disable"]
    assert cloud.local == [b"wake", b"consent", b"approve", b"question"]
    assert len(devices.store.list_memories(owner)) == 1
    devices.provider.assert_called_once()
    assert "Хмарне розпізнавання вимкнено." in devices.spoken
    assert devices.voice.take_sample() is None


def test_local_approval_starting_in_the_speaker_tail_cannot_write(devices, cloud):
    owner = devices.known()
    cloud.remote.return_value = Result("Запам'ятай, що я люблю чай.", "ok")

    def early_yes():
        # An early clip must be rejected before any recognition.
        cloud.capture.gate.audible_until = cloud.capture.received
        return b"approve"

    cloud.run(b"wake", b"consent", b"command", early_yes, None)
    assert cloud.uploads == [b"command"]
    assert not devices.store.list_memories(owner)
    devices.provider.assert_not_called()


def test_cloud_is_gated_by_each_local_speaker_check(devices, enrolled, cloud):
    owner, factory = enrolled
    cloud.whisper.side_effect = [
        "Робот, привіт, давай поговоримо",
        "Так, я згоден",
        "Підтверджую код 372",
        "Стоп",
        "Яка погода?",
    ]
    cloud.remote.side_effect = [
        Result("Робот, покажи мої факти", "ok"),
        Result("Запам'ятай, що я люблю чай.", "ok"),
    ]
    cloud.run(b"owner", b"owner", b"owner", b"owner", b"owner", b"short", b"other")
    assert cloud.uploads == [b"owner", b"owner"]
    assert factory.return_value.sample.call_count == 7
    assert len(devices.store.list_memories(owner)) == 1
    assert devices.spoken[-1] == registered._VOICE_REFUSAL
    devices.provider.assert_not_called()


def test_cloud_success_after_face_loss_never_reaches_chat(devices, cloud):
    devices.known()

    def lose_face(_pcm, allowed):
        assert allowed()
        devices.watch.valid.return_value = False
        assert not allowed()
        return Result("stale words", "success")

    cloud.remote.side_effect = lose_face
    cloud.run(b"wake", b"consent", b"question")
    assert cloud.uploads == [b"question"]
    devices.provider.assert_not_called()
    assert devices.spoken[-1] == registered.REFUSAL


def test_cloud_consent_in_the_echo_tail_is_never_recognized(devices, cloud):
    devices.known()

    def early_consent():
        cloud.capture.gate.audible_until = cloud.capture.received
        return b"consent"

    cloud.run(b"wake", early_consent, None)
    assert cloud.local == [b"wake"]
    assert not cloud.uploads
    devices.provider.assert_not_called()


def test_room_noise_cannot_cancel_cloud_transcription_or_replace_a_turn(devices, cloud):
    owner = devices.known()
    cloud.capture.score = lambda audio: float(audio.any())

    def transcribe(_pcm, allowed):
        assert cloud.capture.transcribing and allowed()
        for value in [5000] * 20 + [0] * 20:
            cloud.capture.process(time.monotonic(), value.to_bytes(2, "little") * FRAME)
        assert allowed()
        return Result("Яка погода?", "success")

    cloud.remote.side_effect = transcribe
    cloud.run(b"wake", b"consent", b"question", None)
    assert not cloud.capture.transcribing
    assert cloud.uploads == [b"question"]
    devices.provider.assert_called_once()
    assert devices.spoken.count("answer") == 1
    ((session, _),) = devices.store.list_sessions(owner)
    assert devices.store.turn_count(owner, session) == 1


@pytest.mark.parametrize("provider", ["local", "elevenlabs"])
def test_no_cloud_uses_whisper_for_wake_and_chat(devices, cloud, monkeypatch, provider):
    devices.known()
    monkeypatch.setenv("AGENT_STT_PROVIDER", provider)
    cloud.transcripts[b"ordinary"] = "Яка погода?"
    cloud.run(b"wake", b"ordinary", None)
    assert devices.spoken == ["Привіт, Юра!", "answer", STANDBY]
    assert cloud.uploads == []
    assert cloud.local == [b"wake", b"ordinary"]


def test_cloud_opt_out_during_choice_also_cancels_local_write(devices, cloud):
    owner = devices.known()
    cloud.remote.return_value = Result("Запам'ятай, що я люблю чай.", "ok")
    cloud.transcripts[b"question"] = "Де мій чай?"
    cloud.run(b"wake", b"consent", b"command", b"withdraw", b"question", None)
    assert "Хмарне розпізнавання вимкнено." in devices.spoken
    assert not devices.store.list_memories(owner)
    assert cloud.uploads == [b"command"]
    assert cloud.local == [b"wake", b"consent", b"withdraw", b"question"]
    devices.provider.assert_called_once()


def test_unclear_consent_keeps_verified_chat_local(devices, enrolled, cloud):
    cloud.whisper.side_effect = [
        "Робот, привіт, давай поговоримо",
        "Так",
        "Де мій чай?",
    ]
    cloud.run(b"owner", b"short", b"owner", None)
    assert cloud.uploads == []
    assert cloud.local == [b"owner", b"short", b"owner"]
    devices.provider.assert_called_once()
    assert devices.spoken[-2:] == ["answer", STANDBY]


def test_addressed_question_in_active_chat_uses_cloud_after_speaker_check(
    devices, enrolled, cloud
):
    cloud.whisper.side_effect = ["Робот, привіт, давай поговоримо", "Так, я згоден"]
    cloud.remote.return_value = Result("Робот, де мій чай?", "ok")
    cloud.run(b"owner", b"owner", b"owner", None)
    assert cloud.uploads == [b"owner"]
    devices.provider.assert_called_once()
    assert devices.provider.call_args.args[2].text == "де мій чай?"


def test_cloud_hand_question_still_uses_local_camera(devices, cloud, monkeypatch):
    devices.known()
    look = Mock(return_value=Observation("чашка"))
    monkeypatch.setattr(registered.ObjectReader, "ask", look)
    cloud.remote.return_value = Result("Що в мене в руці?", "ok")
    cloud.run(b"wake", b"consent", b"look", None)
    assert cloud.uploads == [b"look"]
    devices.provider.assert_not_called()
    assert look.call_args.args[1] is True


def test_cloud_wait_deadline_falls_back_once_and_drops_late_success(
    devices, cloud, monkeypatch
):
    from threading import Event

    release = Event()
    finished = Event()
    monkeypatch.setenv("AGENT_STT_TIMEOUT_SECONDS", "1")
    devices.known()

    def slow(_pcm, allowed):
        if release.wait(4) and not allowed():
            finished.set()
        return Result("late", "success")

    def finish():
        release.set()

    cloud.remote.side_effect = slow
    cloud.transcripts[b"question"] = "Де мій чай?"
    cloud.run(b"wake", b"consent", b"question", finish)
    assert finished.wait(2)
    assert cloud.uploads == [b"question"]
    assert cloud.local == [b"wake", b"consent", b"question"]
    devices.provider.assert_called_once()
    assert devices.provider.call_args.args[2].text == "Де мій чай?"
    assert devices.spoken.count("answer") == 1


def test_cloud_consent_expires_at_standby(devices, cloud):
    devices.known()
    cloud.transcripts[b"second"] = "Як справи?"
    cloud.run(b"wake", b"consent", b"first", None, b"wake", b"no", b"second", None)
    assert cloud.uploads == [b"first"]
    assert cloud.local == [b"wake", b"consent", b"wake", b"no", b"second"]
    assert devices.provider.call_count == 2


def test_voice_setup_withdraws_uploads_even_on_refusal(devices, setup_voice, cloud):
    owner = devices.known()
    cloud.remote.return_value = Result("Запам'ятай мій голос", "ok")
    cloud.transcripts[b"private"] = "Як справи?"
    cloud.run(b"wake", b"consent", b"command", b"withdraw", b"private", None)
    assert devices.store.speaker_reference(owner) is None
    assert cloud.uploads == [b"command"]
    assert cloud.local == [b"wake", b"consent", b"withdraw", b"private"]
    devices.provider.assert_called_once()


def test_late_voice_samples_after_timeout_stay_local(devices, setup_voice, cloud):
    owner = devices.known()
    cloud.remote.return_value = Result("Запам'ятай мій голос", "ok")
    cloud.transcripts.update(
        {
            b"late-sample": speaker_enrollment.PHRASES[0],
            b"late-code": _CODE[0],
            b"question": "Як справи?",
        }
    )
    cloud.run(
        b"wake",
        b"consent",
        b"command",
        b"approve",
        None,
        b"late-sample",
        b"late-code",
        b"question",
        None,
    )
    assert devices.store.speaker_reference(owner) is None
    assert cloud.uploads == [b"command"]
    assert cloud.local == [
        b"wake",
        b"consent",
        b"approve",
        b"late-sample",
        b"late-code",
        b"question",
    ]
    devices.provider.assert_called_once()
    assert devices.provider.call_args.args[2].text == "Як справи?"


def test_voice_setup_stays_local_then_cloud_resumes(devices, setup_voice, cloud):
    cloud.whisper.side_effect = [
        "Робот",
        "Так, я згоден",
        "Так",
        *speaker_enrollment.PHRASES,
        _CODE[0],
        "Покажи мої факти",
    ]
    cloud.remote.side_effect = [
        Result("Так", "ok"),
        Result("Юра", "ok"),
        Result("Так", "ok"),
        Result("Як справи?", "ok"),
    ]
    cloud.run(
        b"wake",
        b"consent",
        b"create",
        b"name",
        b"confirm",
        b"voice-consent",
        *(pcm for _, pcm in _SAMPLES),
        _CODE[1],
        b"owner",
        b"owner",
        None,
    )
    ((owner, _, _),) = devices.store.face_references()
    assert devices.store.speaker_reference(owner)
    assert NO_FACTS in devices.spoken
    assert cloud.uploads == [b"create", b"name", b"confirm", b"owner"]
    assert cloud.local == [
        b"wake",
        b"consent",
        b"voice-consent",
        *(pcm for _, pcm in _SAMPLES),
        _CODE[1],
        b"owner",
    ]
    devices.provider.assert_called_once()
