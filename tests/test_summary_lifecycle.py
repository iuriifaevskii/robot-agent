"""Refresh an old summary safely across limit changes, failures and stale jobs."""

import asyncio
from concurrent.futures import Future
from threading import Event

import pytest
from pydantic_ai import models

from robot_agent import agent, background, chat, cli, storage
from robot_agent.context import fit_summary
from robot_agent.identity import resolve_user
from tests.test_cli import _isolate_env
from tests.test_sessions import _seed_turns
from tests.test_summary import (
    _install,
    _run,
    _setup,
    _store_summary,
    _summary_rows,
    _turns,
)
from tests.test_usage import TODAY, _clock


@pytest.mark.parametrize("final", [False, True])
def test_refresh_uses_lowered_limit_for_previous_summary(monkeypatch, final):
    database = _setup(monkeypatch)
    session = _seed_turns(database, _turns(5))
    previous = "A sentence. " * 320
    _store_summary(database, session, previous, 2)
    monkeypatch.setenv("AGENT_MAX_REQUEST_INPUT_TOKENS", "2000")
    backend = _install(monkeypatch, ["New summary."])

    _run(monkeypatch, ["/exit --summarize"] if final else ["q6", "/exit"])

    (sent,) = backend.summarizer
    assert previous not in sent.prompt
    assert fit_summary(previous, 1000) in sent.prompt
    assert _summary_rows(database) == [(session, "New summary.", 5 if final else 4)]


@pytest.mark.parametrize("final", [False, True])
def test_stale_completion_is_charged_once_without_overwriting(monkeypatch, final):
    database = _setup(monkeypatch)
    session = _seed_turns(database, _turns(3))
    monkeypatch.setenv("AGENT_DAILY_MAX_REQUESTS", "9")
    monkeypatch.setenv("AGENT_SESSION_MAX_REQUESTS", "9")
    _clock(monkeypatch)
    backend = _install(monkeypatch, ["Late summary."])
    respond = backend.respond

    def concurrent_update(sent):
        if sent.is_summary:
            _store_summary(database, session, "More recent.", 3)
        return respond(sent)

    monkeypatch.setattr(backend, "respond", concurrent_update)
    _run(monkeypatch, ["/exit --summarize"] if final else ["q4", "/exit"])

    assert _summary_rows(database) == [(session, "More recent.", 3)]
    store = storage.connect(database)
    expected = (1, 10, 5) if final else (2, 20, 10)
    assert store.daily_usage(TODAY) == expected
    assert store.session_usage(resolve_user().user_id, session) == expected


def test_worker_exception_preserves_chat_and_backs_off(monkeypatch, capsys, caplog):
    database = _setup(monkeypatch)
    session = _seed_turns(database, _turns(3))
    backend = _install(monkeypatch, ["Recovered."])
    attempts = []

    def worker(work):
        attempts.append(work)
        result = Future()
        if len(attempts) == 1:
            result.set_exception(RuntimeError("private text"))
        else:
            result.set_result(work())
        return result

    monkeypatch.setattr(background, "start", worker)
    _run(monkeypatch, ["q4", "q5", "q6", "q7", "/exit"])

    assert len(attempts) == 2
    assert len(backend.main) == 4
    assert "User: q1" in backend.main[1].prompt
    assert _summary_rows(database) == [(session, "Recovered.", 4)]
    assert "private text" not in caplog.text + capsys.readouterr().err


def test_verified_worker_cancels_async_provider_on_loss(monkeypatch):
    database = _isolate_env(monkeypatch)
    session = _seed_turns(database, _turns(4))
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    entered, revoked, stopped = Event(), Event(), Event()

    class SlowAgent:
        def __init__(self, *_args, **_kwargs):
            pass

        async def run(self, *_args, **_kwargs):
            entered.set()
            try:
                await asyncio.sleep(5)
            finally:
                stopped.set()

    monkeypatch.setattr(agent, "Agent", SlowAgent)
    current = cli._open_chat(resolve_user(), 2)
    current.summary_permitted = lambda: not revoked.is_set()
    limits = agent.ModelLimits(2, 4096, 256, summary_after_turns=2)

    chat._start_summary("test-model", limits, current)
    assert entered.wait(2)
    revoked.set()
    assert stopped.wait(2)
    chat.cancel_summary(current)
    assert current.summary_job is None
    assert current.store.load_summary(current.user_id, session) is None
    assert current.store.turn_count(current.user_id, session) == 4
    current.store.close()
