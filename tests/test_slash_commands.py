"""Unknown slash commands are refused locally; /help lists the local commands."""

import pytest

from robot_agent import cli
from tests.test_cli import (
    _isolate_env,
    _message_rows,
    _ModelScript,
    _replace_model,
    _scripted_input,
)
from tests.test_draft_recovery import _draft_rows
from tests.test_sessions import _ready
from tests.test_usage import _rows


def test_unknown_command_is_refused_without_a_model_request(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    database = _ready(monkeypatch)
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    monkeypatch.setenv("AGENT_DAILY_MAX_REQUESTS", "5")
    calls = _replace_model(monkeypatch, _ModelScript(replies=["unused"]))
    _scripted_input(monkeypatch, ["/memroy list", "/exit"])

    cli.main()

    assert calls == []
    assert calls.token_counts == []
    assert _message_rows(database) == []
    assert _draft_rows(database) == []
    assert _rows(database) == []
    captured = capsys.readouterr()
    assert captured.out == ""
    assert (
        captured.err == "Unknown command: /memroy. Type /help to list the commands.\n"
    )


def test_help_lists_the_local_commands_without_a_model_request(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ready(monkeypatch)
    calls = _replace_model(monkeypatch, _ModelScript(replies=["unused"]))
    _scripted_input(monkeypatch, ["/help", "/exit"])

    cli.main()

    assert calls == []
    out = capsys.readouterr().out
    for name in (
        "/new",
        "/sessions",
        "/resume",
        "/time",
        "/memory",
        "/user",
        "/draft",
        "/exit",
    ):
        assert name in out


def test_help_works_without_openai_configuration(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _isolate_env(monkeypatch)
    _scripted_input(monkeypatch, ["/help", "/exit"])

    cli.main()

    captured = capsys.readouterr()
    assert "/memory" in captured.out
    assert captured.err == ""


def test_help_with_an_argument_prints_usage(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _ready(monkeypatch)
    _scripted_input(monkeypatch, ["/help me", "/exit"])

    cli.main()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "Usage: /help\n"


@pytest.mark.parametrize(
    ("line", "prompt"),
    [("hello", "hello"), (" /memroy list", "/memroy list"), ("see /help", "see /help")],
)
def test_other_lines_reach_the_model(
    monkeypatch: pytest.MonkeyPatch, line: str, prompt: str
) -> None:
    _ready(monkeypatch)
    calls = _replace_model(monkeypatch, _ModelScript(replies=["reply"]))
    _scripted_input(monkeypatch, [line, "/exit"])

    cli.main()

    assert [call.prompt for call in calls] == [prompt]
