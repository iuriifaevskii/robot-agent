"""/exit --summarize makes one explicit, bounded final session summary."""

import pytest
from pydantic_ai import AgentRunError, UsageLimitExceeded
from pydantic_ai.usage import RunUsage

from robot_agent import chat, cli, storage
from robot_agent.storage import ConversationStore, StorageError
from tests.test_cli import _exchange
from tests.test_context import _prompts
from tests.test_session_budget import _REQUEST_REFUSAL as _SESSION_REFUSAL
from tests.test_session_budget import _session_limit, _session_rows
from tests.test_sessions import _seed_turns, _user_id
from tests.test_summary import (
    _LIMIT_ERROR,
    _SUMMARY,
    _install,
    _run,
    _saved,
    _setup,
    _store_summary,
    _summary_rows,
    _turns,
)
from tests.test_usage import _TOKEN_REFUSAL as _DAILY_REFUSAL
from tests.test_usage import TODAY, _clock, _limit, _rows, _seed_usage
from tests.test_users import _profile

_COMMAND = "/exit --summarize"
_USAGE = RunUsage(requests=1, input_tokens=10, output_tokens=5)


def _fail(*_args: object) -> None:
    raise AssertionError("must not be called")


def _storage_error(message: str):
    def fail(*_args: object) -> None:
        raise StorageError(message)

    return fail


def test_disabled_setting_exits_without_reading_or_calling_anything(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch, after="0")
    session_id = _seed_turns(database, _turns(5))
    _store_summary(database, session_id, _SUMMARY, 2)
    backend = _install(monkeypatch)
    monkeypatch.setattr(ConversationStore, "load_summary", _fail)
    monkeypatch.setattr(ConversationStore, "turn_count", _fail)
    monkeypatch.setattr(ConversationStore, "save_summary", _fail)

    _run(monkeypatch, [_COMMAND])

    assert chat.SUMMARY_DISABLED in capsys.readouterr().err
    assert backend.summarizer == []
    assert backend.main == []
    assert _summary_rows(database) == [(session_id, _SUMMARY, 2)]


@pytest.mark.parametrize(
    ("turns", "covered"),
    [
        pytest.param(0, None, id="empty"),
        pytest.param(4, 4, id="fully-covered"),
        pytest.param(3, 2, id="one-short"),
        pytest.param(1, None, id="one-short-without-summary"),
    ],
)
def test_too_few_new_turns_exit_locally(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    turns: int,
    covered: int | None,
) -> None:
    database = _setup(monkeypatch)
    _clock(monkeypatch)
    _limit(monkeypatch, requests="100")
    session_id = _seed_turns(database, _turns(turns))
    if covered is not None:
        _store_summary(database, session_id, _SUMMARY, covered)
    before = _summary_rows(database)
    backend = _install(monkeypatch)

    _run(monkeypatch, [_COMMAND])

    assert "Too few new turns" in capsys.readouterr().err
    assert backend.summarizer == []
    assert backend.main == []
    assert _summary_rows(database) == before
    assert _rows(database) == []


def test_final_summary_covers_the_recent_window_and_never_chats(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(5))
    _store_summary(database, session_id, "S1", 3)
    backend = _install(monkeypatch, ["S2"])

    _run(monkeypatch, [_COMMAND])

    assert len(backend.summarizer) == 1
    request = backend.summarizer[0]
    assert "tools" not in request.init
    assert request.history == []
    prompt = request.prompt
    assert "S1" in prompt
    assert prompt.index("q4") < prompt.index("a4") < prompt.index("q5")
    assert prompt.index("q5") < prompt.index("a5")
    for left_out in ("q1", "q2", "q3", "a3", _COMMAND):
        assert left_out not in prompt
    assert backend.main == []
    assert _summary_rows(database) == [(session_id, "S2", 5)]
    assert len(_saved(database, session_id)) == 10
    assert "Summarized 2 new turns." in capsys.readouterr().err


def test_unchanged_session_is_not_paid_for_twice_and_resumes_on_the_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(5))
    first = _install(monkeypatch, [_SUMMARY])
    _run(monkeypatch, [_COMMAND])
    assert len(first.summarizer) == 1

    second = _install(monkeypatch)
    _run(monkeypatch, [_COMMAND])
    assert second.summarizer == []

    third = _install(monkeypatch)
    _run(monkeypatch, ["q6", "/exit"])

    assert third.summarizer == []
    assert third.main[0].prompt.count(_SUMMARY) == 1
    assert third.main[0].history == []
    assert "q1" not in third.main[0].prompt
    assert _summary_rows(database) == [(session_id, _SUMMARY, 5)]
    assert _prompts(_saved(database, session_id)) == [
        "q1",
        "q2",
        "q3",
        "q4",
        "q5",
        "q6",
    ]


def test_only_the_selected_users_session_is_summarized_and_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    _clock(monkeypatch)
    _limit(monkeypatch, requests="100")
    _session_limit(monkeypatch, requests="100")
    local_session = _seed_turns(database, _turns(4))
    _store_summary(database, local_session, "LOCAL SUMMARY", 1)
    other = _profile(database)
    other_session = storage.connect(database).ensure_session(other, "Ana")
    store = storage.connect(database)
    for number in (1, 2, 3):
        store.append_turn(
            other, other_session, _exchange(f"beta{number}", f"reply{number}")
        )
    backend = _install(monkeypatch, ["OTHER SUMMARY"])

    _run(monkeypatch, [f"/user use {other}", _COMMAND])

    assert len(backend.summarizer) == 1
    prompt = backend.summarizer[0].prompt
    assert "beta1" in prompt
    assert "beta3" in prompt
    assert "q1" not in prompt
    assert "LOCAL SUMMARY" not in prompt
    assert _summary_rows(database) == sorted(
        [(local_session, "LOCAL SUMMARY", 1), (other_session, "OTHER SUMMARY", 3)]
    )
    assert _session_rows(database) == [(other_session, 1, 10, 5)]
    assert _rows(database) == [(TODAY, 1, 10, 5)]
    assert len(_saved(database, local_session)) == 8


@pytest.mark.parametrize(
    "refusal",
    ["daily", "session", "unreadable"],
)
def test_blocked_budget_makes_no_provider_call(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    refusal: str,
) -> None:
    database = _setup(monkeypatch)
    _clock(monkeypatch)
    session_id = _seed_turns(database, _turns(5))
    _store_summary(database, session_id, "S1", 1)
    backend = _install(monkeypatch, ["unused"])
    if refusal == "daily":
        _limit(monkeypatch, tokens="1000")
        _seed_usage(database, TODAY, 1, 1000)
        expected = _DAILY_REFUSAL
    elif refusal == "session":
        _session_limit(monkeypatch, requests="2")
        storage.connect(database).add_session_usage(_user_id(), session_id, 3, 0, 0)
        expected = _SESSION_REFUSAL
    else:
        _limit(monkeypatch, requests="5")
        monkeypatch.setattr(
            ConversationStore, "daily_usage", _storage_error("Usage unreadable.")
        )
        expected = "Usage unreadable.\n"

    _run(monkeypatch, [_COMMAND])

    assert capsys.readouterr().err == expected
    assert backend.summarizer == []
    assert _summary_rows(database) == [(session_id, "S1", 1)]


_FAILURES = [
    pytest.param(AgentRunError("provider down"), False, (0, 0, 0), id="provider"),
    pytest.param(UsageLimitExceeded(_LIMIT_ERROR), False, (0, 0, 0), id="input"),
    pytest.param(KeyboardInterrupt(), False, (0, 0, 0), id="interrupt"),
    pytest.param("   ", False, (1, 10, 5), id="empty"),
    pytest.param("x" * 1025, False, (1, 10, 5), id="too-long"),
    pytest.param("ok", True, (1, 10, 5), id="save-failure"),
]


@pytest.mark.parametrize(("outcome", "save_fails", "usage"), _FAILURES)
def test_a_failed_attempt_exits_once_and_keeps_the_previous_summary(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    outcome: str | BaseException,
    save_fails: bool,
    usage: tuple[int, int, int],
) -> None:
    database = _setup(monkeypatch)
    _clock(monkeypatch)
    _limit(monkeypatch, requests="100")
    session_id = _seed_turns(database, _turns(5))
    _store_summary(database, session_id, "S1", 2)
    backend = _install(monkeypatch, [outcome], [_USAGE])
    if save_fails:
        monkeypatch.setattr(
            ConversationStore,
            "save_summary",
            _storage_error(storage.SUMMARY_SAVE_FAILED),
        )

    _run(monkeypatch, [_COMMAND])

    assert len(backend.summarizer) == 1
    assert backend.main == []
    assert capsys.readouterr().err.lower().count("final summary") == 1
    assert _summary_rows(database) == [(session_id, "S1", 2)]
    assert _rows(database) == ([(TODAY, *usage)] if usage[0] else [])


def test_read_failure_makes_no_attempt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(4))
    _store_summary(database, session_id, "S1", 1)
    backend = _install(monkeypatch, ["unused"])
    monkeypatch.setattr(
        ConversationStore, "load_summary", _storage_error("Summary unreadable.")
    )

    _run(monkeypatch, [_COMMAND])

    assert backend.summarizer == []
    assert "Summary unreadable." in capsys.readouterr().err
    assert _summary_rows(database) == [(session_id, "S1", 1)]


def test_an_earlier_summary_failure_suppresses_the_final_attempt(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch)
    _seed_turns(database, _turns(4))
    backend = _install(monkeypatch, [AgentRunError("provider down")])

    _run(monkeypatch, ["q5", _COMMAND])

    assert len(backend.summarizer) == 1
    assert "after an earlier summary failure" in capsys.readouterr().err
    assert _summary_rows(database) == []


def test_no_other_way_of_leaving_or_switching_summarizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = _setup(monkeypatch)
    session_id = _seed_turns(database, _turns(5))
    other = _profile(database)
    backend = _install(monkeypatch)

    _run(monkeypatch, ["/exit"])
    _run(monkeypatch, [])
    _run(monkeypatch, ["/new", f"/resume {session_id}", f"/user use {other}"])

    def interrupt(_prompt: str = "") -> str:
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", interrupt)
    cli.main()

    assert backend.summarizer == []
    assert backend.main == []
    assert _summary_rows(database) == []
