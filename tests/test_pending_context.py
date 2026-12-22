"""Pending exchanges bridge the gap before the next rolling summary."""

from concurrent.futures import Future

import pytest
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart

from robot_agent import background, cli, storage
from robot_agent.context import PENDING_LABEL
from tests.test_cli import _exchange, _tool_turn
from tests.test_context import _prompts
from tests.test_sessions import _insert_user, _seed_turns, _user_id
from tests.test_summary import (
    _install,
    _run,
    _saved,
    _setup,
    _store_summary,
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
    monkeypatch.setattr(background, "start", lambda _work: Future())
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
    session = _seed_turns(database, [_exchange(_NAME, "ok"), *_turns(13, start=2)])
    backend = _install(monkeypatch, [_NAME])

    _run(monkeypatch, [_QUESTION, "next", "later"])

    (summary,) = backend.summarizer
    assert summary.prompt.count(_NAME) == 1
    assert "User: q3" in summary.prompt
    assert "User: q4" not in summary.prompt
    assert _summary_rows(database) == [(session, _NAME, 3)]
    first, second, third = backend.main
    assert first.prompt.index(PENDING_LABEL) < first.prompt.index(_NAME)
    assert second.prompt.count(_NAME) == 1
    assert PENDING_LABEL not in second.prompt
    recent = [f"q{i}" for i in range(4, 15)]
    assert _prompts(second.history) == [*recent, _QUESTION]
    assert third.prompt.index(_NAME) < third.prompt.index(PENDING_LABEL)
    assert third.prompt.count("User: q4") == 1
    assert _prompts(third.history) == [*recent[1:], _QUESTION, "next"]


def test_pending_context_survives_voice_restart_but_stays_in_session(monkeypatch):
    database = _setup(monkeypatch, window="12", after="5")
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
    database = _setup(monkeypatch, after="3")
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


@pytest.mark.parametrize(
    ("window", "batch"), [(2, 2), (6, 3), (12, 3), (20, 4), (12, 5), (6, 10)]
)
def test_every_pending_turn_is_available_until_summary(monkeypatch, window, batch):
    database = _setup(monkeypatch, window=str(window), after=str(batch))
    session = _seed_turns(database, _turns(window + batch - 1))
    backend = _install(monkeypatch, ["condensed"])

    _run(monkeypatch, ["before", "after"])

    before, after = backend.main
    pending = [f"User: q{i}\nAssistant: a{i}" for i in range(1, batch)]
    assert "\n".join(pending) in before.prompt
    assert before.prompt.count("User: ") == batch - 1
    assert _prompts(before.history) == [f"q{i}" for i in range(batch, batch + window)]
    assert PENDING_LABEL not in after.prompt and "condensed" in after.prompt
    assert len(backend.summarizer) == 1
    assert _summary_rows(database) == [(session, "condensed", batch)]


def test_long_ukrainian_exchanges_reach_model_and_stay_out_of_history(monkeypatch):
    database = _setup(monkeypatch, window="2", after="5")
    monkeypatch.setenv("AGENT_MAX_REQUEST_INPUT_TOKENS", "12000")
    long_reply = "Сьогодні працюємо над голосом. " * 80
    session = _seed_turns(database, [_exchange(_NAME, long_reply), *_turns(4)])
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    seen = []

    def respond(messages, _info):
        seen.append(_prompts(messages))
        return ModelResponse(parts=[TextPart(content="ok")])

    model = _LocalFunctionModel(respond)
    _use_model(monkeypatch, model)
    _run(monkeypatch, [_QUESTION])

    (prompts,) = seen
    assert prompts[:-1] == ["q3", "q4"]
    assert prompts[-1].count(long_reply) == 1
    assert prompts[-1].count(_NAME) == 1
    assert model.token_counts == 1
    assert _prompts(_saved(database, session))[-1] == _QUESTION


def test_restart_recomputes_gap_from_new_settings_and_coverage(monkeypatch):
    database = _setup(monkeypatch, window="5", after="4")
    session = _seed_turns(database, _turns(8))
    _store_summary(database, session, "covered", 4)
    backend = _install(monkeypatch, ["updated"])
    _run(monkeypatch, ["wide"])
    monkeypatch.setenv("AGENT_MAX_HISTORY_TURNS", "2")
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "6")
    _run(monkeypatch, ["narrow"])
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "2")
    _run(monkeypatch, ["due", "next"])

    wide, narrow, due, following = backend.main
    assert PENDING_LABEL not in wide.prompt
    assert _prompts(wide.history) == ["q5", "q6", "q7", "q8"]
    assert narrow.prompt.count("User: ") == 3
    assert "User: q5" in narrow.prompt and "User: q7" in narrow.prompt
    assert _prompts(narrow.history) == ["q8", "wide"]
    assert due.prompt.count("User: ") == 4
    assert PENDING_LABEL not in following.prompt and "updated" in following.prompt
    assert _summary_rows(database) == [(session, "updated", 9)]


def test_large_batch_stops_at_oversized_row_and_checks_ownership(monkeypatch):
    database = _setup(monkeypatch, after="1000000")
    oversized = _exchange("oversized", "x" * storage.MAX_PENDING_READ_BYTES)
    session = _seed_turns(database, [*_turns(6), oversized, *_turns(2, start=8)])
    backend = _install(monkeypatch)

    _run(monkeypatch, ["first", "second", "third", "fourth"])

    first, second, third, fourth = backend.main
    assert first.prompt == "first"
    assert "User: q8" in second.prompt and "oversized" not in second.prompt
    assert third.prompt.index("User: q8") < third.prompt.index("User: q9")
    assert "q6" not in fourth.prompt
    assert fourth.prompt.index("User: q8") < fourth.prompt.index("User: first")
    assert not backend.summarizer
    store = storage.connect(database)
    with pytest.raises(storage.StorageError, match=storage.NOT_OWNER):
        list(store.iter_pending_turns("other", session, 1, 3))


def test_pending_read_caps_total_serialized_bytes(monkeypatch):
    database = _setup(monkeypatch, after="1000000")
    size = storage.MAX_PENDING_READ_BYTES // 3
    turns = [_exchange(f"turn-{i}", "x" * size) for i in range(4)]
    session = _seed_turns(database, turns)
    store = storage.connect(database)
    loaded = list(store.iter_pending_turns(_user_id(), session, 1, 4))
    assert [_prompts(turn) for turn in loaded] == [["turn-3"], ["turn-2"]]


@pytest.mark.parametrize(("window", "after"), [("0", "3"), ("2", "1")])
def test_zero_window_and_immediate_summary_keep_existing_behavior(
    monkeypatch, window, after
):
    database = _setup(monkeypatch, window=window, after=after)
    _seed_turns(database, _turns(1 if window == "0" else 2))
    backend = _install(monkeypatch, ["short"])

    _run(monkeypatch, ["probe"])

    assert PENDING_LABEL not in backend.main[0].prompt
    assert len(backend.summarizer) == (0 if window == "0" else 1)


def test_pending_read_failure_keeps_recent_context(monkeypatch, capsys):
    database = _setup(monkeypatch, after="3")
    _seed_turns(database, _turns(3))
    backend = _install(monkeypatch)

    def fail(*args):
        raise storage.StorageError("unavailable")

    monkeypatch.setattr(storage.ConversationStore, "iter_pending_turns", fail)
    _run(monkeypatch, ["probe"])

    assert "pending context skipped" in capsys.readouterr().err
    (call,) = backend.main
    assert call.prompt == "probe"
    assert _prompts(call.history) == ["q2", "q3"]
