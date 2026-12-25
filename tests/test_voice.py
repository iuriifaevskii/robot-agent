"""Voice mode uses the existing chat and never submits audio or retries a turn."""
# ruff: noqa: RUF001

import json
import subprocess
import wave
from concurrent.futures import Future
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic_ai import AgentRunError, models
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart

from robot_agent import background, cli, tools, voice
from robot_agent.agent import SUMMARY_INSTRUCTION
from robot_agent.voice import LocalVoice, VoiceError
from tests.test_cli import (
    _configure,
    _exchange,
    _isolate_env,
    _message_rows,
    _ModelScript,
    _replace_model,
    _scripted_input,
)
from tests.test_tools import _LocalFunctionModel, _use_model


def finish_at_once(work):
    future = Future()
    future.set_result(work())
    return future


class FakeAudio:
    def __init__(self, transcripts, fail_first_play=False):
        self.transcripts = iter(transcripts)
        self.events = []
        self.fail_first_play = fail_first_play

    def check(self):
        pass

    def listen(self):
        self.events.append("listen")
        item = next(self.transcripts)
        if isinstance(item, BaseException):
            raise item
        return item

    def speak(self, text):
        self.events.append(("speak", text))
        if self.fail_first_play:
            self.fail_first_play = False
            raise VoiceError("Playback failed.")


def use_audio(monkeypatch, audio, commands):
    monkeypatch.setattr(cli, "LocalVoice", lambda *_args: audio)
    _scripted_input(monkeypatch, commands)


@pytest.mark.parametrize(
    ("mode", "args"),
    [(None, {"pi": True}), ("voice", {}), ("robot", {"voice": True})],
)
def test_default_pi_and_explicit_voice_launches(monkeypatch, mode, args):
    _isolate_env(monkeypatch)
    if mode:
        monkeypatch.setenv("AGENT_MODE", mode)
    monkeypatch.setenv("AGENT_HANDS_FREE", "0")
    audio = FakeAudio(["Котра година?"])
    use_audio(monkeypatch, audio, ["", "/exit"])
    cli.main(**args)
    assert audio.events[0] == "listen"
    assert audio.events[1][0] == "speak"


def test_voice_shares_history_and_replays_without_another_turn(monkeypatch, capsys):
    database = _isolate_env(monkeypatch)
    _configure(monkeypatch)
    first = _exchange("first", "one")
    second = _exchange("and then?", "two")
    calls = _replace_model(
        monkeypatch,
        _ModelScript(replies=["one", "two"], histories=[first, first + second]),
    )
    audio = FakeAudio(["first", "and then?"], fail_first_play=True)
    use_audio(monkeypatch, audio, ["", "/replay", "", "/exit"])
    cli.main(voice=True)
    assert [c.prompt for c in calls] == ["first", "and then?"]
    assert calls[1].message_history == first
    assert audio.events == [
        "listen",
        ("speak", "one"),
        ("speak", "one"),
        "listen",
        ("speak", "two"),
    ]
    assert len(_message_rows(database)) == 2
    assert "Playback failed." in capsys.readouterr().err

    # A fresh text process opens exactly the two turns recorded by voice.
    calls = _replace_model(monkeypatch, _ModelScript(replies=["three"]))
    _scripted_input(monkeypatch, ["continue", "/exit"])
    cli.main()
    assert calls[0].message_history == first + second


def test_spoken_instructions_apply_only_to_voice_chat(monkeypatch, tmp_path):
    database = _isolate_env(monkeypatch)
    _configure(monkeypatch)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    style = tmp_path / "tone.txt"
    style.write_text("Use gentle humor.", encoding="utf-8")
    monkeypatch.setenv("AGENT_STYLE_FILE", str(style))
    monkeypatch.setenv("AGENT_REPLY_LANGUAGE", "en")
    monkeypatch.setenv("AGENT_MAX_HISTORY_TURNS", "1")
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "1")
    instructions = []

    def respond(messages, _info):
        request = messages[-1]
        assert isinstance(request, ModelRequest)
        instructions.append(request.instructions)
        return ModelResponse(parts=[TextPart(content="A short reply.")])

    _use_model(monkeypatch, _LocalFunctionModel(respond))
    monkeypatch.setattr(background, "start", finish_at_once)
    _scripted_input(monkeypatch, ["first", "/exit"])
    cli.main()
    audio = FakeAudio(["second", "third"])
    use_audio(monkeypatch, audio, ["", "/replay", "", "/exit"])
    cli.main(voice=True)

    typed, spoken, summary, follow_up, _ = instructions
    assert "Today you communicate through text." in typed
    assert "transcript of the person's speech" not in typed
    assert "transcript of the person's speech" in spoken
    assert "text-only" not in spoken
    assert "default reply language is en." in spoken
    assert "avoid a string of follow-up questions" in spoken.lower()
    assert "/memory save" in spoken
    assert spoken.endswith("Use gentle humor.")
    assert follow_up == spoken
    assert summary == SUMMARY_INSTRUCTION
    assert audio.events.count(("speak", "A short reply.")) == 3
    rows = _message_rows(database)
    assert len(rows) == 3
    assert all("Use gentle humor." not in body for _, _, body in rows)


def test_offline_time_silence_cancel_and_spoken_commands(monkeypatch, capsys):
    database = _isolate_env(monkeypatch)
    calls = _replace_model(monkeypatch, _ModelScript())
    monkeypatch.setattr(
        tools, "read_local_clock", lambda: datetime(2026, 1, 1, 13, 22, tzinfo=UTC)
    )
    audio = FakeAudio(
        [
            "",
            KeyboardInterrupt(),
            "/memory save wrong",
            "/user use other",
            "Котра година?",
            "hello",
        ]
    )
    use_audio(monkeypatch, audio, [""] * 6 + ["/exit"])
    cli.main(voice=True)
    assert calls == []
    assert _message_rows(database) == []
    assert [e for e in audio.events if e != "listen"] == [
        ("speak", "Зараз тринадцять годин та двадцять дві хвилини."),
        (
            "speak",
            "Розмову з моделлю ще не налаштовано. "
            "Пам'ять, чернетки й час працюють і без цього.",
        ),
    ]
    err = capsys.readouterr().err
    assert "No speech" in err and "cancelled" in err and "Missing configuration" in err


def test_failed_chat_does_not_play_old_reply(monkeypatch, capsys):
    database = _isolate_env(monkeypatch)
    _configure(monkeypatch)
    _replace_model(monkeypatch, _ModelScript(error=AgentRunError("unavailable")))
    audio = FakeAudio(["Котра година?", "question", VoiceError("Recording failed.")])
    use_audio(monkeypatch, audio, ["", "", "", "/exit"])
    cli.main(voice=True)
    assert [e for e in audio.events if e != "listen"][1:] == [
        ("speak", "Не вдалося отримати відповідь. Спробуй сказати ще раз.")
    ]
    assert _message_rows(database) == []
    assert "Recording failed." in capsys.readouterr().err


def write_wav(path, frames):
    with wave.open(str(path), "wb") as f:
        f.setparams((1, 2, voice.SAMPLE_RATE, 0, "NONE", "not compressed"))
        f.writeframes(b"\x00\x00" * frames)


@pytest.mark.parametrize(
    ("frames", "transcript", "expected"),
    [
        (0, "", ""),
        (4000, "[BLANK_AUDIO]\n(музика)", ""),
        (4000, "Привіт (друже)!\nЯк ти?", "Привіт (друже)! Як ти?"),
    ],
)
def test_capture_cleans_files_and_filters_non_speech(
    monkeypatch, frames, transcript, expected
):
    files = []

    def run(_stage, args, **_kwargs):
        if args[0] == "rec":
            path = Path(args[args.index("trim") - 1])
            write_wav(path, frames)
        else:
            assert frames
            path = Path(args[args.index("-of") + 1] + ".txt")
            path.write_text(transcript, encoding="utf-8")
        files.append(path)

    monkeypatch.setattr(voice, "_run", run)
    assert LocalVoice().listen() == expected
    assert files and all(not path.exists() for path in files)


@pytest.mark.parametrize("stage", ["rec", "whisper-cli", "piper_tts", "play"])
def test_native_stage_failure_cleans_up(monkeypatch, tmp_path, stage):
    engine = LocalVoice(piper_model=tmp_path / "voice.onnx")
    Path(f"{engine.piper_model}.json").write_text("{}", encoding="utf-8")
    files = []

    def run(args, **_kwargs):
        if "piper_tts" in args:
            path = Path(args[args.index("-f") + 1])
            files.append(path)
            write_wav(path, 4000)
        if args[0] == "rec":
            path = Path(args[args.index("trim") - 1])
            files.append(path)
            write_wav(path, 4000)
        if stage in args:
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(VoiceError, match="failed"):
        if stage in ("rec", "whisper-cli"):
            LocalVoice().listen()
        else:
            engine.speak("Привіт!")
    assert files and all(not path.exists() for path in files)


def test_voice_setup_is_optional_and_reports_missing_components(monkeypatch, tmp_path):
    _isolate_env(monkeypatch)
    monkeypatch.setattr(voice.shutil, "which", lambda name: None)
    _scripted_input(monkeypatch, ["/exit"])
    cli.main()
    with pytest.raises(VoiceError, match="rec is missing"):
        LocalVoice().check()
    monkeypatch.setattr(voice.shutil, "which", lambda name: name)
    monkeypatch.setattr(voice, "find_spec", lambda name: None)
    with pytest.raises(VoiceError, match="requirements-voice"):
        LocalVoice().check()
    monkeypatch.setattr(voice, "find_spec", lambda name: True)
    engine = LocalVoice(tmp_path / "model.bin", tmp_path / "voice.onnx")
    with pytest.raises(VoiceError, match=r"model\.bin"):
        engine.check()
    engine.whisper_model.touch()
    engine.piper_model.touch()
    with pytest.raises(VoiceError, match=r"voice\.onnx\.json"):
        engine.check()
    Path(f"{engine.piper_model}.json").touch()
    engine.check()


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("text", "привіт, олено! п'ять. код нуль сім."),
        ("espeak", "Привіт, Олено! П\u2019ять. Код 07."),
    ],
)
def test_piper_speaks_capitals_and_names_in_a_ukrainian_reply(
    monkeypatch, tmp_path, kind, expected
):
    engine = LocalVoice(piper_model=tmp_path / "voice.onnx")
    symbols = {key: [i] for i, key in enumerate("пок'")}
    config = {
        "phoneme_type": kind,
        "phoneme_id_map": symbols,
        "language": {"family": "uk"},
    }
    Path(f"{engine.piper_model}.json").write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "spoken.wav"

    def run(stage, args, *, text):
        assert text == expected
        write_wav(output, 4000)

    monkeypatch.setattr(voice, "_run", run)
    engine.synthesize("Привіт, Олено! П\u2019ять. Код 07.", output)


def test_mouth_is_only_used_for_playback_of_local_chat_and_replay(monkeypatch):
    database = _isolate_env(monkeypatch)
    _configure(monkeypatch)
    calls = _replace_model(monkeypatch, _ModelScript(replies=["answer"]))
    events = []
    inputs = iter(["Котра година?", "hello"])
    monkeypatch.setenv("AGENT_MOUTH_PORT", "/dev/ttyAMA0")
    monkeypatch.setattr(LocalVoice, "check", lambda self: None)
    monkeypatch.setattr(tools, "spoken_ukrainian_time", lambda: "clock")

    def listen(_voice):
        events.append("listen")
        return next(inputs)

    def synthesize(_voice, text, path):
        events.append(f"synthesize {text}")
        path.write_text(text, encoding="utf-8")

    @contextmanager
    def mouth_session(port, _report, _eyes):
        assert port == "/dev/ttyAMA0"
        events.append("open")
        yield lambda path: events.append("play " + path.read_text(encoding="utf-8"))
        events.append("close")

    monkeypatch.setattr(LocalVoice, "listen", listen)
    monkeypatch.setattr(LocalVoice, "synthesize", synthesize)
    monkeypatch.setattr(cli, "mouth_playback", mouth_session)
    _scripted_input(monkeypatch, ["", "", "/replay", "/exit"])
    cli.main(voice=True)
    assert events == [
        "open",
        "listen",
        "synthesize clock",
        "play clock",
        "listen",
        "synthesize answer",
        "play answer",
        "synthesize answer",
        "play answer",
        "close",
    ]
    assert [call.prompt for call in calls] == ["hello"]
    assert len(_message_rows(database)) == 1
