"""Pending exchanges bridge the gap before the next rolling summary."""

import pytest
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart

from robot_agent import cli, storage
from robot_agent.context import MAX_PENDING_CHARS, PENDING_LABEL
from tests.test_cli import _exchange, _ModelScript, _replace_model, _tool_turn
from tests.test_context import _prompts
from tests.test_sessions import _insert_user, _seed_turns
from tests.test_summary import (
    _install,
    _run,
    _saved,
    _setup,
    _summary_rows,
    _turns,
)
from tests.test_tools import _LocalFunctionModel, _use_model
from tests.test_voice import FakeAudio, use_audio

_NAME = "Для робота я обрав ім'я Орбіта"
_QUESTION = "Яке ім'я ми обрали?"


@pytest.mark.parametrize("completed", [12, 13, 14])
def test_first_turn_reaches_the_provider_once(monkeypatch, completed):
    database = _setup(monkeypatch, window="12", after="3")
    turns = [_exchange(_NAME, "ok"), *_turns(completed - 1, start=2)]
    session = _seed_turns(database, turns)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    seen = []

    def respond(messages, _info):
        seen.append(_prompts(messages))
        return ModelResponse(parts=[TextPart(content="ok")])

    _use_model(monkeypatch, _LocalFunctionModel(respond))
    _run(monkeypatch, [_QUESTION])

    (prompts,) = seen
    assert len(prompts) == 13
    assert "".join(prompts).count(_NAME) == 1
    assert prompts[-1].endswith(_QUESTION)
    assert (PENDING_LABEL in prompts[-1]) == (completed > 12)
    assert _summary_rows(database) == []
    assert _prompts(_saved(database, session))[-1] == _QUESTION


def test_summary_replaces_pending_turns_and_the_next_batch_starts(monkeypatch):
    database = _setup(monkeypatch, window="12", after="3")
    session = _seed_turns(database, [_exchange(_NAME, "ok"), *_turns(14, start=2)])
    backend = _install(monkeypatch, [_NAME])

    _run(monkeypatch, [_QUESTION, "next"])

    (summary,) = backend.summarizer
    assert summary.prompt.count(_NAME) == 1
    assert "User: q3" in summary.prompt
    assert "User: q4" not in summary.prompt
    assert _summary_rows(database) == [(session, _NAME, 3)]
    first, second = backend.main
    assert first.prompt.count(_NAME) == 1
    assert PENDING_LABEL not in first.prompt
    assert _prompts(first.history) == [f"q{i}" for i in range(4, 16)]
    assert second.prompt.index(_NAME) < second.prompt.index(PENDING_LABEL)
    assert second.prompt.count("User: q4") == 1
    assert _prompts(second.history) == [f"q{i}" for i in range(5, 16)] + [_QUESTION]


def test_pending_context_survives_voice_restart_but_stays_in_session(monkeypatch):
    database = _setup(monkeypatch, window="12", after="3")
    session = _seed_turns(database, [_exchange(_NAME, "ok"), *_turns(12, start=2)])
    _insert_user(database, "other", "Other")
    backend = _install(monkeypatch)

    _run(monkeypatch, ["first probe"])
    audio = FakeAudio([_QUESTION])
    use_audio(monkeypatch, audio, ["", "/replay", "/exit"])
    cli.main(voice=True)
    _run(monkeypatch, ["/new", "fresh", "/user use other", "other probe"])

    first, voice, fresh, other = backend.main
    assert first.prompt.count(_NAME) == voice.prompt.count(_NAME) == 1
    assert voice.prompt.index(_NAME) < voice.prompt.index("User: q2")
    assert _prompts(voice.history)[-1] == "first probe"
    assert audio.events == ["listen", ("speak", "reply 2"), ("speak", "reply 2")]
    assert _prompts(_saved(database, session))[-2:] == ["first probe", _QUESTION]
    assert fresh.prompt == "fresh" and other.prompt == "other probe"
    assert fresh.history == other.history == []
    assert not backend.summarizer


def test_pending_tool_turn_excludes_tool_data_and_never_enters_summary(monkeypatch):
    database = _setup(monkeypatch)
    turns = [_tool_turn("weather", "warm"), *_turns(2, start=2)]
    session = _seed_turns(database, turns)
    backend = _install(monkeypatch, ["short"])

    _run(monkeypatch, ["probe", "/exit --summarize"])

    (chat,) = backend.main
    assert "User: weather\nAssistant: warm" in chat.prompt
    assert "get_weather" not in chat.prompt and "sunny" not in chat.prompt
    (summary,) = backend.summarizer
    assert summary.prompt.count("User: weather") == 1
    assert PENDING_LABEL not in summary.prompt
    assert _saved(database, session)[:4] == turns[0]


def test_large_threshold_prefers_newest_whole_exchanges(monkeypatch):
    database = _setup(monkeypatch, after="100")
    oversized = _exchange("long", "x" * MAX_PENDING_CHARS)
    _seed_turns(database, [*_turns(6), oversized, *_turns(2, start=8)])
    backend = _install(monkeypatch)

    _run(monkeypatch, ["first", "second", "third", "fourth"])

    first, second, third, fourth = backend.main
    assert first.prompt == "first"
    assert "User: q8" in second.prompt and "long" not in second.prompt
    assert third.prompt.index("User: q8") < third.prompt.index("User: q9")
    assert "long" not in third.prompt
    assert "User: q8" not in fourth.prompt
    assert fourth.prompt.index("User: q9") < fourth.prompt.index("User: first")
    assert not backend.summarizer


@pytest.mark.parametrize(("window", "after"), [("0", "3"), ("2", "1")])
def test_zero_window_and_immediate_summary_keep_existing_behavior(
    monkeypatch, window, after
):
    database = _setup(monkeypatch, window=window, after=after)
    _seed_turns(database, _turns(1 if window == "0" else 3))
    backend = _install(monkeypatch, ["short"])

    _run(monkeypatch, ["probe"])

    assert PENDING_LABEL not in backend.main[0].prompt
    assert len(backend.summarizer) == (0 if window == "0" else 1)


def test_pending_read_failure_keeps_recent_context(monkeypatch, capsys):
    database = _setup(monkeypatch)
    _seed_turns(database, _turns(3))
    backend = _install(monkeypatch)

    def fail(*args):
        raise storage.StorageError("unavailable")

    monkeypatch.setattr(storage.ConversationStore, "load_turns", fail)
    _run(monkeypatch, ["probe"])

    assert "pending context skipped" in capsys.readouterr().err
    (call,) = backend.main
    assert call.prompt == "probe"
    assert _prompts(call.history) == ["q2", "q3"]


def test_input_limit_still_refuses_once_without_saving_or_retrying(monkeypatch, capsys):
    database = _setup(monkeypatch)
    session = _seed_turns(database, _turns(3))
    calls = _replace_model(monkeypatch, _ModelScript(token_counts=[4097]))

    _run(monkeypatch, ["probe"])

    assert not calls
    (counted,) = calls.token_counts
    assert PENDING_LABEL in counted.prompt
    assert "input token limit of 4096" in capsys.readouterr().err
    assert _prompts(_saved(database, session)) == ["q1", "q2", "q3"]
