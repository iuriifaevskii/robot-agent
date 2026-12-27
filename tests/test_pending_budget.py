"""Size pending context before the first generation, with a local model."""

import pytest
from pydantic_ai import AgentRunError, models
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.usage import RequestUsage

from robot_agent import storage
from robot_agent.context import PENDING_LABEL
from robot_agent.conversation import ConversationStyle
from tests.test_context import _prompts
from tests.test_sessions import _seed_turns, _user_id
from tests.test_summary import _run, _saved, _setup, _store_summary, _turns
from tests.test_tools import _fix_clock, _LocalFunctionModel, _use_model
from tests.test_usage import TODAY, _clock


class _CountingModel(_LocalFunctionModel):
    """Record counts and generations separately. No provider access."""

    def __init__(self, counts, respond):
        super().__init__(respond)
        self.counts = iter(counts)
        self.checked = []

    async def count_tokens(self, messages, model_settings, model_request_parameters):
        self.checked.append(_prompts(messages))
        return RequestUsage(input_tokens=next(self.counts))


def _prepare(monkeypatch, limit):
    database = _setup(monkeypatch, window="2", after="6")
    session = _seed_turns(database, _turns(8))
    _store_summary(database, session, "previous summary", 1)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    monkeypatch.setenv("AGENT_MAX_REQUEST_INPUT_TOKENS", str(limit))
    monkeypatch.setenv("AGENT_MAX_RECALLED_MEMORIES", "1")
    monkeypatch.setenv("AGENT_SESSION_MAX_REQUESTS", "1")
    return database, session


@pytest.mark.parametrize(
    ("limit", "sizes"),
    [(2500, [5]), (2300, [5, 3]), (2100, [5, 3, 1]), (2000, [5, 3, 1, 0])],
)
def test_preflight_keeps_newest_whole_turns(monkeypatch, limit, sizes):
    database, session = _prepare(monkeypatch, limit)
    _clock(monkeypatch)
    monkeypatch.setenv("AGENT_DAILY_MAX_REQUESTS", "1")
    generated = []

    def respond(messages, _info):
        assert messages[-1].instructions == ConversationStyle().instructions
        generated.append(_prompts(messages))
        return ModelResponse(
            parts=[TextPart(content="ok")],
            usage=RequestUsage(input_tokens=limit, output_tokens=1),
        )

    model = _CountingModel([2500, 2300, 2100, 2000], respond)
    _use_model(monkeypatch, model)
    _run(monkeypatch, ["/memory save espresso without sugar", "espresso?", "blocked"])

    assert len(model.checked) == len(sizes)
    for prompts, size in zip(model.checked, sizes, strict=True):
        assert prompts[:-1] == ["q7", "q8"]
        sent = prompts[-1]
        assert (PENDING_LABEL in sent) == bool(size)
        assert sent.count("previous summary") == 1
        assert sent.count("espresso without sugar") == 1
        assert sent.endswith("espresso?")
        assert sent.count("User: ") == size
        for i in range(2, 7):
            assert (f"User: q{i}\nAssistant: a{i}" in sent) == (i > 6 - size)
    assert generated == [model.checked[-1]]
    assert _prompts(_saved(database, session))[-1] == "espresso?"
    store = storage.connect(database)
    assert store.session_usage(_user_id(), session) == (1, limit, 1)
    assert store.daily_usage(TODAY) == (1, limit, 1)


def test_even_base_prompt_exceeds_limit_without_generation(monkeypatch, capsys):
    database, session = _prepare(monkeypatch, 1999)

    def unexpected(messages, _info):
        pytest.fail("over-limit request reached generation")

    model = _CountingModel([2500, 2300, 2100, 2000, 2000, 2000], unexpected)
    _use_model(monkeypatch, model)
    _run(monkeypatch, ["probe"])

    assert [len(sent) - 1 for sent in model.checked] == [2, 2, 2, 2, 1, 0]
    assert "previous summary" in model.checked[-1][-1]
    assert PENDING_LABEL not in model.checked[-1][-1]
    assert "input token limit of 1999" in capsys.readouterr().err
    assert len(_prompts(_saved(database, session))) == 8
    assert storage.connect(database).session_usage(_user_id(), session) == (0, 0, 0)


@pytest.mark.parametrize("failure", ["provider", "response", "tool"])
@pytest.mark.parametrize("rejected", [0, 4])
def test_no_replay_once_generation_starts(monkeypatch, failure, rejected, capsys):
    database, session = _prepare(monkeypatch, 2500)
    monkeypatch.setenv("AGENT_SAVE_FAILED_INPUT", "1")
    clock_calls = _fix_clock(monkeypatch)
    generations = []

    def respond(messages, _info):
        generations.append(_prompts(messages))
        if failure == "provider":
            raise AgentRunError("unavailable")
        if failure == "tool":
            call = ToolCallPart(tool_name="current_local_time", args={})
            return ModelResponse(parts=[call])
        return ModelResponse(
            parts=[TextPart(content="oversize")],
            usage=RequestUsage(input_tokens=2501, output_tokens=1),
        )

    model = _CountingModel([2501] * rejected + [2500, 2501], respond)
    _use_model(monkeypatch, model)
    _run(monkeypatch, ["probe"])

    assert len(generations) == 1
    assert len(model.checked) == rejected + (2 if failure == "tool" else 1)
    assert clock_calls[0] == (1 if failure == "tool" else 0)
    assert "Agent request failed" in capsys.readouterr().err
    assert len(_prompts(_saved(database, session))) == 8
    assert storage.connect(database).load_draft(_user_id(), session) == "probe"
