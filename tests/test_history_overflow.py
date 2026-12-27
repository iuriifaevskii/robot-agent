"""An oversized history can shrink for one request without losing saved turns."""

import pytest
from pydantic_ai import models
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)

from robot_agent.context import PENDING_LABEL
from tests.test_cli import _exchange
from tests.test_context import _prompts
from tests.test_pending_budget import _CountingModel
from tests.test_sessions import _seed_turns
from tests.test_summary import _run, _saved, _setup, _turns
from tests.test_tools import _parts, _use_model


@pytest.mark.parametrize(("keep", "checks"), [(2, 5), (1, 6), (0, 7)])
def test_trim_only_for_the_current_request(monkeypatch, keep, checks):
    database = _setup(monkeypatch, window="4", after="10")
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    monkeypatch.setenv("AGENT_MAX_REQUEST_INPUT_TOKENS", "2000")
    # Use a registered tool so the provider receives native call and return parts.
    question, answer = _exchange("time", "09:23")
    call = ToolCallPart(tool_name="current_local_time", args={}, tool_call_id="t1")
    result = ToolReturnPart(
        tool_name="current_local_time", content="09:23", tool_call_id="t1"
    )
    tool = [question, ModelResponse(parts=[call]), ModelRequest(parts=[result]), answer]
    turns = [*_turns(7), tool, _exchange("latest", "ok")]
    session = _seed_turns(database, turns)
    generated = []

    def respond(messages, _info):
        generated.append(list(messages))
        return ModelResponse(parts=[TextPart(content="ok")])

    model = _CountingModel([2001] * (checks - 1) + [2000, 1000], respond)
    _use_model(monkeypatch, model)
    _run(monkeypatch, ["short", "follow up"])

    first, following = generated
    history = ["q6", "q7", "time", "latest"]
    assert [sent[:-1] for sent in model.checked[:4]] == [history] * 4
    assert [sent[-1].count("User: ") for sent in model.checked[:4]] == [5, 3, 1, 0]
    assert len(model.checked) == checks + 1
    assert _prompts(first) == ["time", "latest", "short"][2 - keep :]
    paired = [
        part
        for part in _parts(first)
        if isinstance(part, (ToolCallPart, ToolReturnPart))
    ]
    assert paired == (_parts(tool)[1:3] if keep == 2 else [])

    # q7 was omitted from the shortened history. It remains in the next window.
    assert _prompts(following)[:-1] == ["q7", "time", "latest", "short"]
    assert PENDING_LABEL in _prompts(following)[-1]
    saved = _saved(database, session)
    original = [message for turn in turns for message in turn]
    assert saved[: len(original)] == original
    assert _prompts(saved[len(original) :]) == ["short", "follow up"]
