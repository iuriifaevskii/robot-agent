"""Recover the last failed or interrupted chat input per session after restart."""

import sqlite3
from pathlib import Path

import pytest
from pydantic_ai import AgentRunError

from robot_agent.chat import DRAFT_SAVED_MESSAGE
from robot_agent.cli import DRAFT_DISCARDED, NO_DRAFT
from robot_agent.storage import DRAFT_SAVE_FAILED
from tests.test_cli import (
    _exchange,
    _message_rows,
    _ModelScript,
    _replace_model,
    _usage,
)
from tests.test_sessions import _ready, _seed_turns
from tests.test_summary import _install, _run, _setup, _summary_rows, _turns
from tests.test_usage import TODAY, _clock, _limit, _rows


def _draft_rows(database: Path) -> list[tuple[str, str]]:
    with sqlite3.connect(database) as connection:
        rows = connection.execute(
            "SELECT session_id, text FROM drafts ORDER BY session_id"
        ).fetchall()
    return [(str(row[0]), str(row[1])) for row in rows]


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(AgentRunError("connection failed"), id="request-error"),
        pytest.param(KeyboardInterrupt(), id="interrupted-chat"),
    ],
)
def test_enabled_draft_survives_restart_show_and_discard(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: BaseException,
) -> None:
    database = _ready(monkeypatch)
    _clock(monkeypatch)
    _limit(monkeypatch, requests="1")
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    _replace_model(monkeypatch, _ModelScript(error=error))

    _run(monkeypatch, ["long failed line"])
    first = capsys.readouterr()
    assert DRAFT_SAVED_MESSAGE in first.err
    assert first.out == ""
    assert _message_rows(database) == []

    # Restart with saving off and budget exhausted: show & discard still work.
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "0")
    with sqlite3.connect(database) as connection:
        connection.execute(
            "INSERT INTO daily_usage (day, requests, input_tokens, output_tokens) "
            "VALUES (?, 1, 0, 0)",
            (TODAY,),
        )
    calls = _replace_model(monkeypatch, _ModelScript())

    _run(monkeypatch, ["/draft show", "/draft discard"])
    restarted = capsys.readouterr()
    assert restarted.out == f"long failed line\n{DRAFT_DISCARDED}\n"
    assert restarted.err == ""
    assert calls == []
    assert _rows(database) == [(TODAY, 1, 0, 0)]
    assert _message_rows(database) == []

    # Restart again: discard persisted.
    calls_after = _replace_model(monkeypatch, _ModelScript())
    _run(monkeypatch, ["/draft show"])
    after = capsys.readouterr()
    assert after.out == f"{NO_DRAFT}\n"
    assert after.err == ""
    assert calls_after == []
    assert _draft_rows(database) == []


def test_interrupted_rolling_summary_saves_original_line_as_draft(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _setup(monkeypatch)
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    _seed_turns(database, _turns(4))
    _install(monkeypatch, [KeyboardInterrupt()])

    _run(monkeypatch, ["unsent question", "/exit"])
    first = capsys.readouterr()
    assert DRAFT_SAVED_MESSAGE in first.err
    assert _summary_rows(database) == []

    calls = _replace_model(monkeypatch, _ModelScript())
    _run(monkeypatch, ["/draft show"])
    assert capsys.readouterr().out == "unsent question\n"
    assert calls == []


def test_drafts_are_isolated_across_two_sessions_and_two_profiles(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _ready(monkeypatch)
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    _replace_model(monkeypatch, _ModelScript(error=AgentRunError("boom")))

    _run(monkeypatch, ["u1 session1 draft", "/new"])
    first_out = capsys.readouterr().out.splitlines()
    session2_id = first_out[-1]

    _run(monkeypatch, ["u1 session2 draft", "/user create Alice"])
    alice_id = capsys.readouterr().out.splitlines()[-1]

    _run(monkeypatch, [f"/user use {alice_id}", "alice draft"])
    capsys.readouterr()

    # Alice sees only her draft, then discards it.
    _run(
        monkeypatch,
        [f"/user use {alice_id}", "/draft show", "/draft discard", "/draft show"],
    )
    alice_out = capsys.readouterr().out.splitlines()
    assert alice_out == [alice_id, "alice draft", DRAFT_DISCARDED, NO_DRAFT]

    # Default user's session 2 still has its own draft; discarding it keeps session 1.
    _run(
        monkeypatch,
        [f"/resume {session2_id}", "/draft show", "/draft discard", "/draft show"],
    )
    s2_out = capsys.readouterr().out.splitlines()
    assert s2_out == [session2_id, "u1 session2 draft", DRAFT_DISCARDED, NO_DRAFT]

    # Default user's session 1 draft is untouched.
    _run(monkeypatch, ["/sessions"])
    sessions = [line.split()[0] for line in capsys.readouterr().out.splitlines()]
    session1_id = next(sid for sid in sessions if sid != session2_id)
    _run(monkeypatch, [f"/resume {session1_id}", "/draft show"])
    assert capsys.readouterr().out.splitlines() == [session1_id, "u1 session1 draft"]


def test_draft_replacement_preservation_and_disabled_mode(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _ready(monkeypatch)
    _clock(monkeypatch)
    _limit(monkeypatch, requests="1")

    # Disabled by default: failure creates no draft.
    _replace_model(monkeypatch, _ModelScript(error=AgentRunError("offline")))
    _run(monkeypatch, ["ignored failure", "/draft show"])
    assert capsys.readouterr().out == f"{NO_DRAFT}\n"
    assert _draft_rows(database) == []

    # Enabled: second failure replaces the first draft.
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    _replace_model(monkeypatch, _ModelScript(error=AgentRunError("offline")))
    _run(monkeypatch, ["first failed", "second failed", "/draft show"])
    assert capsys.readouterr().out == "second failed\n"

    # Successful turn and subsequent budget refusal preserve the draft.
    good = _exchange("works", "ok")
    _replace_model(
        monkeypatch,
        _ModelScript(
            replies=["ok"],
            histories=[good],
            new_turns=[good],
            usages=[_usage(1, 5, 2)],
        ),
    )
    _run(monkeypatch, ["works", "refused by budget", "/draft show"])
    captured = capsys.readouterr()
    assert captured.out == "ok\nsecond failed\n"
    assert "Daily request budget reached" in captured.err


def test_draft_write_error_preserves_prior_draft_and_chat_continues(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    database = _ready(monkeypatch)
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    _replace_model(monkeypatch, _ModelScript(error=AgentRunError("offline")))

    _run(monkeypatch, ["prior draft"])
    capsys.readouterr()

    with sqlite3.connect(database) as connection:
        connection.execute(
            "CREATE TRIGGER block_draft_update BEFORE UPDATE ON drafts "
            "BEGIN SELECT RAISE(ABORT, 'write blocked'); END"
        )
    _replace_model(monkeypatch, _ModelScript(error=AgentRunError("offline")))
    _run(monkeypatch, ["new failed line", "/draft show", "/time"])

    captured = capsys.readouterr()
    assert f"Draft not saved: {DRAFT_SAVE_FAILED}" in captured.err
    assert DRAFT_SAVED_MESSAGE not in captured.err
    assert captured.out.splitlines()[0] == "prior draft"
    assert len(captured.out.splitlines()) == 2
    assert [text for _, text in _draft_rows(database)] == ["prior draft"]
