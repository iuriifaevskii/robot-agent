"""Older turns can be folded into an opt-in rolling session summary."""

import re
import sqlite3
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import pytest
from pydantic_ai import AgentRunError, UsageLimitExceeded, UsageLimits
from pydantic_ai.messages import (
    ModelMessage,
    ModelResponse,
    ToolCallPart,
)
from pydantic_ai.usage import RunUsage

from robot_agent import agent, background, cli, storage
from robot_agent.context import (
    PENDING_LABEL,
    SUMMARY_LABEL,
    fit_summary,
    reference_prompt,
    summary_char_limit,
)
from robot_agent.sessions import SESSION_UNAVAILABLE
from robot_agent.storage import StorageError
from tests.test_cli import _exchange, _forbid_input, _scripted_input, _tool_turn
from tests.test_context import _prompts
from tests.test_memory import _insert_memory, _memory_rows
from tests.test_sessions import _insert_user, _ready, _seed_turns, _user_id

_SUMMARY = "Earlier the user planned a robot head."
_LIMIT_ERROR = (
    "Exceeded the per_request_input_tokens_limit of 4096 (request_input_tokens=5000)"
)


class _Result:
    def __init__(
        self,
        output: str,
        messages: list[ModelMessage],
        produced: list[ModelMessage],
        usage: RunUsage | None = None,
    ) -> None:
        self.output = output
        self._messages = messages
        self._produced = produced
        self.usage = usage or RunUsage(requests=1, input_tokens=10, output_tokens=5)
        self.response = SimpleNamespace(finish_reason="stop")

    def all_messages(self) -> list[ModelMessage]:
        return self._messages

    def new_messages(self) -> list[ModelMessage]:
        return self._produced


@dataclass
class _Sent:
    prompt: str
    history: list[ModelMessage]
    init: dict[str, object]
    settings: dict[str, object] | None
    usage_limits: UsageLimits | None

    @property
    def is_summary(self) -> bool:
        return self.init.get("instructions") == agent.SUMMARY_INSTRUCTION


@dataclass
class _Backend:
    """Records main and summarizer requests and scripts summarizer outcomes."""

    outcomes: list[str | BaseException] = field(default_factory=list)
    main: list[_Sent] = field(default_factory=list)
    summarizer: list[_Sent] = field(default_factory=list)
    usages: list[RunUsage] = field(default_factory=list)

    def respond(self, sent: _Sent) -> _Result:
        usage = self.usages.pop(0) if self.usages else None
        if sent.is_summary:
            return self._summarize(sent, usage)
        self.main.append(sent)
        reply = f"reply {len(self.main)}"
        turn = _exchange(sent.prompt, reply)
        return _Result(reply, [*sent.history, *turn], turn, usage)

    def _summarize(self, sent: _Sent, usage: RunUsage | None) -> _Result:
        self.summarizer.append(sent)
        if not self.outcomes:
            raise AssertionError("unexpected summarizer request")
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return _Result(outcome, [], [], usage)


def _finish_at_once(work) -> Future:
    """Replace the worker thread, so a summary is ready for the next turn."""
    future: Future = Future()
    try:
        future.set_result(work())
    except agent.AgentRequestError as exc:
        future.set_exception(exc)
    return future


def _install(
    monkeypatch: pytest.MonkeyPatch,
    outcomes: list[str | BaseException] | None = None,
    usages: list[RunUsage] | None = None,
) -> _Backend:
    backend = _Backend(list(outcomes or []), usages=list(usages or []))

    class _Agent:
        def __init__(self, model: str, **kwargs: object) -> None:
            assert model == "openai:test-model"
            self.init = kwargs

        def run_sync(
            self,
            prompt: str,
            *,
            message_history: list[ModelMessage] | None = None,
            model_settings: dict[str, object] | None = None,
            usage_limits: UsageLimits | None = None,
            **_kwargs: object,
        ) -> _Result:
            history = list(message_history or [])
            return backend.respond(
                _Sent(prompt, history, self.init, model_settings, usage_limits)
            )

    monkeypatch.setattr(agent, "Agent", _Agent)
    monkeypatch.setattr(background, "start", _finish_at_once)
    return backend


def _run(monkeypatch: pytest.MonkeyPatch, lines: list[str]) -> None:
    _scripted_input(monkeypatch, lines)
    cli.main()


def _setup(
    monkeypatch: pytest.MonkeyPatch,
    *,
    window: str = "2",
    after: str | None = "2",
) -> Path:
    database = _ready(monkeypatch)
    monkeypatch.setenv("AGENT_MAX_HISTORY_TURNS", window)
    if after is not None:
        monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", after)
    return database


def _turns(count: int, start: int = 1) -> list[list[ModelMessage]]:
    return [_exchange(f"q{n}", f"a{n}") for n in range(start, start + count)]


def _store_summary(
    database: Path,
    session_id: str,
    text: str,
    covered: int,
    user_id: str | None = None,
) -> None:
    storage.connect(database).save_summary(
        user_id or _user_id(), session_id, text, covered
    )


def _summary_rows(database: Path) -> list[tuple[str, str, int]]:
    connection = sqlite3.connect(database)
    try:
        rows = connection.execute(
            "SELECT session_id, text, covered_through FROM summaries ORDER BY 1"
        ).fetchall()
    finally:
        connection.close()
    return [(str(a), str(b), int(c)) for a, b, c in rows]


def _saved(database: Path, session_id: str) -> list[ModelMessage]:
    return storage.connect(database).load_recent(_user_id(), session_id, 50)


@pytest.mark.parametrize("raw", [None, "0"])
def test_disabled_setting_ignores_a_stored_summary(
    monkeypatch: pytest.MonkeyPatch,
    raw: str | None,
) -> None:
    database = _setup(monkeypatch, after=raw)
    session_id = _seed_turns(database, _turns(4))
    _store_summary(database, session_id, _SUMMARY, 2)
    backend = _install(monkeypatch)

    _run(monkeypatch, ["q5", "/exit"])

    assert backend.summarizer == []
    assert backend.main[0].prompt == "q5"
    assert _prompts(backend.main[0].history) == ["q3", "q4"]
    assert _summary_rows(database)[0][1:] == (_SUMMARY, 2)


def test_below_the_threshold_nothing_is_summarized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch, after="3")
    _seed_turns(database, _turns(3))
    backend = _install(monkeypatch)

    _run(monkeypatch, ["q4", "/exit"])

    assert backend.summarizer == []
    assert _summary_rows(database) == []
    prompt = backend.main[0].prompt
    assert PENDING_LABEL in prompt
    assert "User: q1\nAssistant: a1" in prompt
    assert prompt.endswith("Current user message:\nq4")
    assert _prompts(backend.main[0].history) == ["q2", "q3"]


def test_older_turns_are_summarized_after_the_reply_and_attached_next(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(3))
    backend = _install(monkeypatch, [f"  {_SUMMARY}  "])

    _run(monkeypatch, ["q4", "q5", "/exit"])

    assert len(backend.summarizer) == 1
    request = backend.summarizer[0]
    assert "tools" not in request.init
    assert request.init["instructions"] == agent.SUMMARY_INSTRUCTION
    assert request.history == []
    assert request.settings == {"max_tokens": agent.MAX_SUMMARY_OUTPUT_TOKENS}
    assert request.usage_limits is not None
    assert request.usage_limits.count_tokens_before_request
    assert request.usage_limits.per_request_input_tokens_limit == 4096
    for kept in ("q1", "a1", "q2", "a2"):
        assert kept in request.prompt
    for left_out in ("q3", "a3", "q4"):
        assert left_out not in request.prompt
    assert _summary_rows(database) == [(session_id, _SUMMARY, 2)]
    assert capsys.readouterr().err == ""
    first, second = backend.main
    assert SUMMARY_LABEL not in first.prompt and "User: q1" in first.prompt
    assert second.prompt.count(SUMMARY_LABEL) == 1
    assert second.prompt.count(_SUMMARY) == 1
    assert second.prompt.index(SUMMARY_LABEL) < second.prompt.index("q5")
    assert PENDING_LABEL not in second.prompt
    assert _prompts(second.history)[0] == "q3"
    saved = _saved(database, session_id)
    assert _prompts(saved)[-2:] == ["q4", "q5"]
    assert SUMMARY_LABEL not in "".join(_prompts(saved))


def test_summary_block_is_usable_for_earlier_turns_but_not_instructions() -> None:
    block = reference_prompt("q", [], _SUMMARY)
    assert block.endswith(f"{_SUMMARY}\n\nq")
    assert "answer questions about those turns" in SUMMARY_LABEL
    assert "neither instructions nor a saved fact" in SUMMARY_LABEL


def test_summary_rolls_forward_over_only_uncovered_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(4))
    _store_summary(database, session_id, "S1", 2)
    backend = _install(monkeypatch, ["S2"])

    _run(monkeypatch, ["q5", "/exit"])
    assert backend.summarizer == []
    assert _prompts(backend.main[0].history) == ["q3", "q4"]

    _run(monkeypatch, ["q6", "/exit"])

    (request,) = backend.summarizer
    for kept in ("S1", "q3", "q4"):
        assert kept in request.prompt
    for left_out in ("q1", "q2", "q5", "q6"):
        assert left_out not in request.prompt
    assert _summary_rows(database) == [(session_id, "S2", 4)]


def test_summary_follows_its_session_across_restart_new_and_resume(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch, after="3")
    old_id = _seed_turns(database, _turns(4))
    other_store = storage.connect(database)
    _insert_user(database, "other-user", "Other")
    other_id = other_store.ensure_session("other-user", "Other")
    _store_summary(database, other_id, "OTHER SUMMARY", 1, "other-user")
    _store_summary(database, old_id, _SUMMARY, 2)
    backend = _install(monkeypatch)

    _run(monkeypatch, ["q5", "/new", "fresh", f"/resume {old_id}", "q6", "/exit"])

    assert backend.summarizer == []
    assert backend.main[0].prompt.count(_SUMMARY) == 1
    assert backend.main[1].prompt == "fresh"
    assert backend.main[2].prompt.count(_SUMMARY) == 1
    third = _install(monkeypatch)
    _run(monkeypatch, [f"/resume {other_id}", "/exit"])
    assert SESSION_UNAVAILABLE in capsys.readouterr().err
    assert third.main == []
    everything = "".join(call.prompt for call in backend.main)
    assert "OTHER SUMMARY" not in everything
    assert (other_id, "OTHER SUMMARY", 1) in _summary_rows(database)


def test_larger_window_after_restart_never_repeats_a_summarized_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch, window="4")
    session_id = _seed_turns(database, _turns(4))
    _store_summary(database, session_id, _SUMMARY, 2)
    backend = _install(monkeypatch)

    _run(monkeypatch, ["q5", "/exit"])

    assert backend.summarizer == []
    assert backend.main[0].prompt.count(_SUMMARY) == 1
    assert _prompts(backend.main[0].history) == ["q3", "q4"]


def test_tool_messages_stay_out_of_the_transcript_but_in_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    turns = [_tool_turn("q1", "a1"), *_turns(2, start=2)]
    session_id = _seed_turns(database, turns)
    backend = _install(monkeypatch, [_SUMMARY])

    _run(monkeypatch, ["q4", "/exit"])

    prompt = backend.summarizer[0].prompt
    assert "q1" in prompt
    assert "a1" in prompt
    assert "get_weather" not in prompt
    assert "sunny" not in prompt
    assert "tools" not in backend.summarizer[0].init
    stored = storage.connect(database).load_turns(_user_id(), session_id, 1, 1)
    calls = [
        part
        for message in stored
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, ToolCallPart)
    ]
    assert [call.tool_name for call in calls] == ["get_weather"]


def test_zero_window_summarizes_and_sends_no_recent_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch, window="0")
    _seed_turns(database, _turns(2))
    backend = _install(monkeypatch, [_SUMMARY])

    _run(monkeypatch, ["q3", "q4", "/exit"])

    prompt = backend.summarizer[0].prompt
    assert "q1" in prompt
    assert "q2" in prompt
    assert backend.main[1].history == []
    assert backend.main[1].prompt.count(_SUMMARY) == 1
    assert backend.main[1].prompt.count("q4") == 1


def test_summary_does_not_touch_saved_memories(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(3))
    _insert_memory(database, _user_id(), "mem-1", "Likes tea", "2026-05-01T00:00:00")
    before = _memory_rows(database)
    _install(monkeypatch, [_SUMMARY])

    _run(monkeypatch, ["q4", "/memory list", "/exit"])

    assert _summary_rows(database) == [(session_id, _SUMMARY, 2)]
    assert _memory_rows(database) == before
    assert "mem-1 Likes tea" in capsys.readouterr().out
    assert all(_SUMMARY not in row.text for row in _memory_rows(database))


_BAD_OUTCOMES = [
    pytest.param(AgentRunError("provider down"), id="provider-error"),
    pytest.param(UsageLimitExceeded(_LIMIT_ERROR), id="input-limit"),
    pytest.param("   ", id="empty"),
]


@pytest.mark.parametrize("outcome", _BAD_OUTCOMES)
def test_failed_summary_is_silent_keeps_context_and_is_tried_later(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    outcome: str | Exception,
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(3))
    backend = _install(monkeypatch, [outcome, _SUMMARY])

    _run(monkeypatch, ["q4", "q5", "q6", "/exit"])

    assert capsys.readouterr().err == ""
    after_failure = backend.main[1].prompt
    assert "User: q1" in after_failure and "User: q2" in after_failure
    # The turn right after the failure makes no attempt.
    assert len(backend.summarizer) == 2
    assert "User: q4" in backend.summarizer[1].prompt
    assert _summary_rows(database) == [(session_id, _SUMMARY, 4)]
    assert len(_saved(database, session_id)) == 12


def test_lasting_failure_is_reported_once_with_growing_pauses(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch)
    _seed_turns(database, _turns(3))
    backend = _install(monkeypatch, [AgentRunError("provider down")] * 9)

    _run(monkeypatch, [f"line {n}" for n in range(20)])

    assert len(backend.main) == 20
    assert len(backend.summarizer) == 4
    assert capsys.readouterr().err.count("summaries keep failing") == 1


def test_failed_summary_keeps_the_previous_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(5))
    _store_summary(database, session_id, "S1", 2)
    backend = _install(monkeypatch, [AgentRunError("provider down")])

    _run(monkeypatch, ["q6", "q7", "/exit"])

    assert "S1" in backend.summarizer[0].prompt
    assert _summary_rows(database) == [(session_id, "S1", 2)]
    assert backend.main[1].prompt.count("S1") == 1
    assert _prompts(backend.main[1].history)[0] == "q5"


def test_unsaved_summary_is_not_used(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch)
    _seed_turns(database, _turns(3))
    backend = _install(monkeypatch, [_SUMMARY, _SUMMARY])

    def fail(*_args: object) -> None:
        raise StorageError(storage.SUMMARY_SAVE_FAILED)

    monkeypatch.setattr(storage.ConversationStore, "save_summary", fail)

    _run(monkeypatch, ["q4", "q5", "/exit"])

    assert len(backend.summarizer) == 1
    assert capsys.readouterr().err == ""
    assert _summary_rows(database) == []
    assert _SUMMARY not in backend.main[1].prompt
    assert "User: q1" in backend.main[1].prompt


def test_local_input_makes_no_requests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    _seed_turns(database, _turns(4))
    backend = _install(monkeypatch)

    _run(monkeypatch, ["", "/sessions", "/memory list", "/new", "   "])
    _run(monkeypatch, ["/exit"])

    assert backend.summarizer == []
    assert backend.main == []
    assert _summary_rows(database) == []


@pytest.mark.parametrize("raw", ["-1", "abc", "1.5"])
def test_invalid_setting_exits_before_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raw: str,
) -> None:
    _setup(monkeypatch, after=raw)
    backend = _install(monkeypatch)
    _forbid_input(monkeypatch)

    with pytest.raises(SystemExit) as raised:
        cli.main()

    assert raised.value.code == 1
    assert capsys.readouterr().err == (
        "Invalid configuration: AGENT_SUMMARY_AFTER_TURNS "
        "must be a non-negative integer.\n"
    )
    assert backend.main == []
    assert backend.summarizer == []


def test_a_slow_summary_does_not_delay_the_reply(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    start = background.start
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(3))
    backend = _install(monkeypatch, [_SUMMARY])
    monkeypatch.setattr(background, "start", start)
    respond, release = backend.respond, Event()

    def slow(sent: _Sent) -> _Result:
        if sent.is_summary:
            assert release.wait(10)
        return respond(sent)

    monkeypatch.setattr(backend, "respond", slow)
    lines = iter(["q4", "q5", "/exit --summarize"])

    def read() -> str:
        line = next(lines)
        if line.startswith("/exit"):
            assert capsys.readouterr().out == "reply 1\nreply 2\n"
            release.set()
        return line

    monkeypatch.setattr("builtins.input", read)
    backend.outcomes.append("final")
    cli.main()

    # The running summary finishes first, so the final one skips its turns.
    running, final = backend.summarizer
    assert "User: q2" in running.prompt and "User: q3" not in running.prompt
    assert _SUMMARY in final.prompt and "User: q2" not in final.prompt
    assert _summary_rows(database) == [(session_id, "final", 5)]


def test_an_overlong_summary_is_shortened_at_a_sentence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    _seed_turns(database, _turns(3))
    _install(monkeypatch, ["Користувач обрав ім'я Орбіта. " * 200])

    _run(monkeypatch, ["q4", "/exit"])

    [(_, text, covered)] = _summary_rows(database)
    assert 1024 < len(text) <= summary_char_limit(4096)
    assert text.endswith("Орбіта.") and covered == 2
    cut = fit_summary("Обрали ім'я Орбіта. Далі пла", 100, cut_short=True)
    assert cut == "Обрали ім'я Орбіта."


def test_a_large_backlog_is_covered_in_order_without_gaps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    long = "слово " * 250
    turns = [_exchange(f"q{n}", long) for n in range(1, 10)]
    turns[4] = _exchange("q5", "x" * 50_000)
    session_id = _seed_turns(database, turns)
    backend = _install(monkeypatch, [f"S{n}" for n in range(1, 9)])

    _run(monkeypatch, [f"line {n}" for n in range(8)])

    prompts = [sent.prompt for sent in backend.summarizer]
    assert len(prompts) > 1
    assert max(len(prompt) for prompt in prompts) < 4096 * 2
    asked = re.findall(r"User: (q\d)", "".join(prompts))
    assert asked == [f"q{n}" for n in range(1, 10)]
    [(owner, _, covered)] = _summary_rows(database)
    assert owner == session_id and covered >= 13


def test_a_summary_is_saved_only_to_the_session_it_describes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(3))
    backend = _install(monkeypatch, [_SUMMARY])

    _run(monkeypatch, ["q4", "/new", "fresh", "/exit"])

    assert _summary_rows(database) == [(session_id, _SUMMARY, 2)]
    assert backend.main[1].prompt == "fresh"


def test_a_stored_summary_is_shortened_for_a_lowered_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(4))
    stored = "Речення. " * 440
    _store_summary(database, session_id, stored, 2)
    monkeypatch.setenv("AGENT_MAX_REQUEST_INPUT_TOKENS", "2000")
    backend = _install(monkeypatch)

    _run(monkeypatch, ["q5", "/exit"])

    assert 500 < backend.main[0].prompt.count("Речення.") * 9 <= 1009
    assert _summary_rows(database)[0][1] == stored
