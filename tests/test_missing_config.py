"""Local features work without OpenAI configuration; model requests are refused."""

from pathlib import Path

import pytest

from robot_agent import chat, cli
from tests.test_cli import (
    _forbid_input,
    _isolate_env,
    _message_rows,
    _ModelScript,
    _replace_model,
)
from tests.test_draft_recovery import _draft_rows
from tests.test_sessions import _seed_turns
from tests.test_summary import _install, _run, _summary_rows, _turns
from tests.test_tools import FIXED_TIMESTAMP, _fix_clock
from tests.test_usage import _clock, _limit, _rows

_TIMESTAMP = "2026-11-22T09:30:00+02:00"
_HINT = "Copy .env.example to .env and set the values."
_MISSING_KEY = f"Missing configuration: OPENAI_API_KEY. {_HINT}\n"
_MISSING_MODEL = f"Missing configuration: OPENAI_MODEL. {_HINT}\n"
_MISSING_BOTH = f"Missing configuration: OPENAI_API_KEY, OPENAI_MODEL. {_HINT}\n"

_CASES = [
    pytest.param(False, True, _MISSING_KEY, id="missing-key"),
    pytest.param(True, False, _MISSING_MODEL, id="missing-model"),
    pytest.param(False, False, _MISSING_BOTH, id="missing-both"),
]


def _unconfigured(monkeypatch: pytest.MonkeyPatch, *, key: bool, model: bool) -> Path:
    database = _isolate_env(monkeypatch)
    monkeypatch.setenv("AGENT_MAX_HISTORY_TURNS", "2")
    if key:
        monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    if model:
        monkeypatch.setenv("OPENAI_MODEL", "test-model")
    return database


@pytest.mark.parametrize(("key", "model", "message"), _CASES)
def test_local_commands_work_and_exit_normally(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: bool,
    model: bool,
    message: str,
) -> None:
    database = _unconfigured(monkeypatch, key=key, model=model)
    _fix_clock(monkeypatch)
    calls = _replace_model(monkeypatch, _ModelScript())

    _run(
        monkeypatch,
        [
            "/time",
            "/new",
            "/sessions",
            "/user create Ann",
            "/user list",
            "/memory save likes tea",
            "/memory list",
            "/memory search tea",
            "/draft show",
            "/exit",
        ],
    )

    captured = capsys.readouterr()
    assert captured.err == ""
    assert message not in captured.out
    output = captured.out.splitlines()
    assert output[0] == FIXED_TIMESTAMP
    assert any(line.endswith("likes tea") for line in output)
    assert any("Ann" in line for line in output)
    assert output[-1] == cli.NO_DRAFT
    assert calls == []
    assert calls.token_counts == []
    assert _message_rows(database) == []


@pytest.mark.parametrize(("key", "model", "message"), _CASES)
def test_ordinary_line_reports_once_and_leaves_no_trace(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: bool,
    model: bool,
    message: str,
) -> None:
    database = _unconfigured(monkeypatch, key=key, model=model)
    _clock(monkeypatch)
    _limit(monkeypatch, requests="5")
    monkeypatch.setenv("AGENT_SESSION_MAX_REQUESTS", "5")
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "1")
    calls = _replace_model(monkeypatch, _ModelScript())

    _run(monkeypatch, ["hello there", "/time", "/exit"])

    captured = capsys.readouterr()
    assert captured.err == message
    assert captured.out == f"{_TIMESTAMP}\n"
    assert calls == []
    assert calls.token_counts == []
    assert _message_rows(database) == []
    assert _rows(database) == []
    assert _draft_rows(database) == []
    assert _summary_rows(database) == []


@pytest.mark.parametrize(("key", "model"), [case.values[:2] for case in _CASES])
@pytest.mark.parametrize(
    "skip",
    [
        pytest.param(("0", 5, chat.SUMMARY_DISABLED), id="disabled"),
        pytest.param(("3", 2, "Too few new turns"), id="below-threshold"),
    ],
)
def test_final_summary_keeps_local_skip_reasons(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: bool,
    model: bool,
    skip: tuple[str, int, str],
) -> None:
    after, turns, reason = skip
    database = _unconfigured(monkeypatch, key=key, model=model)
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", after)
    _seed_turns(database, _turns(turns))
    backend = _install(monkeypatch)

    _run(monkeypatch, ["/exit --summarize"])

    error = capsys.readouterr().err
    assert reason in error
    assert "Missing configuration" not in error
    assert backend.summarizer == []
    assert backend.main == []
    assert _summary_rows(database) == []


@pytest.mark.parametrize(("key", "model", "message"), _CASES)
def test_eligible_final_summary_explains_and_exits_without_a_request(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    key: bool,
    model: bool,
    message: str,
) -> None:
    database = _unconfigured(monkeypatch, key=key, model=model)
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "2")
    _clock(monkeypatch)
    _limit(monkeypatch, requests="5")
    _seed_turns(database, _turns(5))
    backend = _install(monkeypatch)

    _run(monkeypatch, ["/exit --summarize"])

    captured = capsys.readouterr()
    assert captured.err == message
    assert captured.out == ""
    assert backend.summarizer == []
    assert backend.main == []
    assert _summary_rows(database) == []
    assert _rows(database) == []


def test_invalid_local_setting_still_exits_before_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _unconfigured(monkeypatch, key=False, model=False)
    monkeypatch.setenv("AGENT_MAX_OUTPUT_TOKENS", "0")
    _forbid_input(monkeypatch)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert capsys.readouterr().err == (
        "Invalid configuration: AGENT_MAX_OUTPUT_TOKENS must be a positive integer.\n"
    )


def test_unopenable_database_still_exits_before_input(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _unconfigured(monkeypatch, key=False, model=False)
    database.mkdir()
    _forbid_input(monkeypatch)

    with pytest.raises(SystemExit) as exc:
        cli.main()

    assert exc.value.code == 1
    assert capsys.readouterr().err == (
        f"Could not open the conversation database: {database}.\n"
    )
