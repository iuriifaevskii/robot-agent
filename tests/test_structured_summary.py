"""A rolling summary keeps independent sections without saving user facts."""

import pytest

from robot_agent.context import SUMMARY_LABEL, SUMMARY_TAGS, fit_summary
from tests.test_cli import _exchange
from tests.test_memory import _memory_rows
from tests.test_sessions import _seed_turns
from tests.test_summary import (
    _install,
    _run,
    _setup,
    _store_summary,
    _summary_rows,
    _turns,
)

_LEGACY = "Ana will test the neck on Monday."
_UPDATED = (
    "[Topic] Robot neck\n"
    "[Decisions] Use UART.\n"
    "[Details] Ana, 2 servos.\n"
    "[Corrections] Test on Tuesday, 2026-12-29.\n"
    "[Open] Which power supply?"
)


def test_update_retains_corrections_and_open_questions_across_restart(monkeypatch):
    database = _setup(monkeypatch)
    monkeypatch.setenv("AGENT_MAX_REQUEST_INPUT_TOKENS", "1000")
    correction = _exchange("Change the test to Tuesday, 2026-12-29.", "OK")
    session = _seed_turns(database, [*_turns(1), correction, *_turns(2, 3)])
    _store_summary(database, session, _LEGACY, 1)
    large = _UPDATED.replace("Robot neck", "Robot neck " + "discussion " * 500)
    update = (
        "[Topic] Robot neck\n"
        "[Decisions] =\n"
        "[Details] =\n"
        "[Corrections] =\n"
        "[Open] -"
    )
    backend = _install(monkeypatch, [large, update])

    _run(monkeypatch, ["q5", "/exit"])

    first = backend.summarizer[0]
    assert _LEGACY in first.prompt and "Change the test" in first.prompt
    assert _LEGACY not in first.init["instructions"]
    assert all(tag in first.init["instructions"] for tag in SUMMARY_TAGS)
    [(owner, summary, covered)] = _summary_rows(database)
    assert owner == session and covered == 3
    assert len(summary) <= 500 and "Monday" not in summary
    assert summary.startswith("[Topic] Robot neck")
    assert summary.splitlines()[1:] == _UPDATED.splitlines()[1:]
    assert fit_summary(summary, 500) == summary

    _run(monkeypatch, ["q6", "q7", "q8", "/exit"])

    expected = _UPDATED.replace("Which power supply?", "-")
    assert len(backend.summarizer) == 2
    assert backend.summarizer[1].prompt.count(summary) == 1
    assert _summary_rows(database) == [(session, expected, 5)]
    assert f"{SUMMARY_LABEL}\n{expected}" in backend.main[-1].prompt
    assert _memory_rows(database) == []


@pytest.mark.parametrize(
    ("previous", "output", "reason"),
    [
        (_LEGACY, "[Topic] Just a heading", "stop"),
        (_LEGACY, '{"topic":', "stop"),
        (_LEGACY, _UPDATED.replace("Use UART.", "="), "stop"),
        (_UPDATED, "Dropped all sections.", "stop"),
        (_UPDATED, _UPDATED.replace("[Open]", "[Details]"), "stop"),
        (_UPDATED, _UPDATED[:-5], "length"),
    ],
)
def test_incomplete_update_preserves_coverage(monkeypatch, previous, output, reason):
    database = _setup(monkeypatch)
    session = _seed_turns(database, _turns(4))
    _store_summary(database, session, previous, 1)
    backend = _install(monkeypatch, [output])
    respond = backend.respond

    def finish(request):
        result = respond(request)
        if request.is_summary:
            result.response.finish_reason = reason
        return result

    monkeypatch.setattr(backend, "respond", finish)
    _run(monkeypatch, ["q5", "q6", "/exit"])

    assert len(backend.summarizer) == 1
    assert _summary_rows(database) == [(session, previous, 1)]
    assert previous in backend.main[-1].prompt
    assert "User: q2" in backend.main[-1].prompt
    assert _memory_rows(database) == []
