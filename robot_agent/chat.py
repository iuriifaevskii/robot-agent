"""Conversation operations shared by typed and spoken input."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

from pydantic_ai.messages import ModelMessage

from robot_agent import tools
from robot_agent.agent import (
    AgentRequestError,
    ModelLimits,
    ModelReply,
    request_reply,
    request_summary,
)
from robot_agent.context import (
    RecalledPrompt,
    recent_turns,
    select_fact_texts,
    sendable_turns,
    summary_span,
    summary_transcript,
)
from robot_agent.conversation import ConversationConfigError
from robot_agent.memory import list_memories
from robot_agent.storage import ConversationStore, StorageError
from robot_agent.usage import (
    NO_BUDGET,
    NO_SESSION_BUDGET,
    UNTRUSTED_MESSAGE,
    DailyBudget,
    SessionBudget,
    UsageCounts,
    blocking_limit,
    refusal_message,
    session_refusal_message,
)
from robot_agent.voice_tools import Command

SUMMARY_DISABLED = (
    "Summaries are disabled. Set AGENT_SUMMARY_AFTER_TURNS to a positive value "
    "to summarize on exit."
)
INTERRUPTED_MESSAGE = "Request interrupted. Nothing was saved for this line."
DRAFT_SAVED_MESSAGE = (
    "Saved failed input as a draft. Use /draft show or /draft discard."
)


class _SummaryState(NamedTuple):
    """The stored summary text, its covered turn position and the saved turns."""

    text: str
    covered: int
    total: int


@dataclass
class ActiveChat:
    """The current user's session and the turns loaded for this process."""

    user_id: str
    display_name: str
    session_id: str
    history: list[ModelMessage]
    store: ConversationStore
    report: Callable[[str], None] = field(
        default=logging.getLogger(__name__).warning, kw_only=True, repr=False
    )
    summary_failed: bool = False
    budget: DailyBudget = NO_BUDGET
    session_budget: SessionBudget = NO_SESSION_BUDGET
    usage_untrusted: bool = False
    save_failed_input: bool = False
    missing_config: tuple[str, ...] = ()


def _provider_ready(chat: ActiveChat) -> bool:
    """Report missing provider configuration before any model work."""
    if not chat.missing_config:
        return True
    joined = ", ".join(chat.missing_config)
    chat.report(
        f"Missing configuration: {joined}. "
        "Copy .env.example to .env and set the values."
    )
    return False


def complete_turn(
    model_name: str,
    text: str,
    limits: ModelLimits,
    chat: ActiveChat,
) -> str | Command | None:
    """Return a saved reply for a conversation turn, or None on failure or refusal.

    The budgets are checked before the summarizer and again before the chat
    request. A refused, failed or interrupted line saves no turn and is not
    retried. A failed or interrupted line may be kept as a draft; a refusal
    never changes the draft. Without provider configuration the line is
    refused first: no tokens are counted and no usage or draft is written.
    """
    if not _provider_ready(chat) or not _budget_open(chat):
        return None
    # Resolve chat configuration before a rolling summary can use the model.
    try:
        _ = limits.style.instructions
    except ConversationConfigError as exc:
        chat.report(str(exc))
        return None
    reply = _model_reply(model_name, text, limits, chat)
    if reply is None:
        return None
    _record_usage(chat, reply.usage)
    limits.check_active()
    chat.store.append_turn(chat.user_id, chat.session_id, reply.produced)
    chat.history = reply.history
    return reply.text


def _model_reply(
    model_name: str,
    text: str,
    limits: ModelLimits,
    chat: ActiveChat,
) -> ModelReply | None:
    """Return the chat reply, or None when the line is refused, failed or interrupted.

    Only the model requests are covered by the interrupt handler, not the
    save of a completed turn.
    """
    try:
        state, outgoing = _summary_context(model_name, limits, chat)
        if not _budget_open(chat):
            return None
        return _reply(
            model_name,
            _recall_prompt(text, state, limits, chat),
            outgoing,
            limits,
            chat,
        )
    except KeyboardInterrupt:
        if limits.cancelled is not None:
            raise
        chat.report(INTERRUPTED_MESSAGE)
        _save_draft(chat, text)
        return None


def _save_draft(chat: ActiveChat, text: str) -> None:
    if not chat.save_failed_input:
        return
    try:
        chat.store.save_draft(chat.user_id, chat.session_id, text)
    except StorageError as exc:
        chat.report(f"Draft not saved: {exc}")
        return
    chat.report(DRAFT_SAVED_MESSAGE)


def _summary_context(
    model_name: str,
    limits: ModelLimits,
    chat: ActiveChat,
) -> tuple[_SummaryState, list[ModelMessage]]:
    """Return summary coverage and the turns to send, refreshing it when due.

    With summaries off, nothing is read and the history is unchanged.
    """
    if limits.summary_after_turns <= 0:
        return _SummaryState("", 0, 0), chat.history
    try:
        state = _summary_state(chat)
    except StorageError as exc:
        chat.report(f"Warning: {exc}")
        return _SummaryState("", 0, 0), chat.history
    state = _refresh_summary(model_name, limits, chat, state)
    count = sendable_turns(state.total, limits.max_history_turns, state.covered)
    return state, recent_turns(chat.history, count)


def _summary_state(chat: ActiveChat) -> _SummaryState:
    stored = chat.store.load_summary(chat.user_id, chat.session_id)
    total = chat.store.turn_count(chat.user_id, chat.session_id)
    if stored is None:
        return _SummaryState("", 0, total)
    return _SummaryState(stored[0], stored[1], total)


def _refresh_summary(
    model_name: str,
    limits: ModelLimits,
    chat: ActiveChat,
    state: _SummaryState,
) -> _SummaryState:
    """Make at most one summarizer request when enough older turns are uncovered.

    A failure or Ctrl+C stops further summary requests in this process; the
    interrupt is passed on to the current line.
    """
    span = summary_span(
        state.total,
        limits.max_history_turns,
        state.covered,
        limits.summary_after_turns,
    )
    if chat.summary_failed or span is None:
        return state
    try:
        text = _summarize(model_name, limits, chat, state, span)
    except AgentRequestError as exc:
        _record_usage(chat, exc.usage)
        limits.check_active()
        return _summary_skipped(chat, state, exc)
    except StorageError as exc:
        return _summary_skipped(chat, state, exc)
    except KeyboardInterrupt:
        chat.summary_failed = True
        raise
    count = span[1] - span[0] + 1
    noun = "turn" if count == 1 else "turns"
    chat.report(f"Summarized {count} earlier {noun}.")
    return _SummaryState(text, span[1], state.total)


def _summary_skipped(
    chat: ActiveChat, state: _SummaryState, exc: Exception
) -> _SummaryState:
    chat.summary_failed = True
    chat.report(f"Warning: summary skipped. {exc}")
    return state


def _summarize(
    model_name: str,
    limits: ModelLimits,
    chat: ActiveChat,
    state: _SummaryState,
    span: tuple[int, int],
) -> str:
    older = chat.store.load_turns(chat.user_id, chat.session_id, span[0], span[1])
    text, usage = request_summary(
        model_name, state.text, summary_transcript(older), limits
    )
    _record_usage(chat, usage)
    limits.check_active()
    chat.store.save_summary(chat.user_id, chat.session_id, text, span[1])
    return text


def final_summary(model_name: str, limits: ModelLimits, chat: ActiveChat) -> None:
    """Summarize the selected session's new turns for /exit --summarize.

    At most one summarizer request is made, over every saved turn the stored
    summary does not cover, including the recent-history window. Any refusal
    or failure is reported once and never stops the exit.
    """
    if limits.summary_after_turns <= 0:
        chat.report(SUMMARY_DISABLED)
        return
    if chat.summary_failed:
        chat.report("Final summary skipped after an earlier summary failure.")
        return
    try:
        state = _summary_state(chat)
    except StorageError as exc:
        chat.report(f"Warning: final summary skipped. {exc}")
        return
    new_turns = state.total - state.covered
    if new_turns < limits.summary_after_turns:
        chat.report(
            f"Too few new turns to summarize: {max(new_turns, 0)} of "
            f"{limits.summary_after_turns} needed."
        )
        return
    if _provider_ready(chat) and _budget_open(chat):
        _attempt_final_summary(model_name, limits, chat, state)


def _attempt_final_summary(
    model_name: str,
    limits: ModelLimits,
    chat: ActiveChat,
    state: _SummaryState,
) -> None:
    span = (state.covered + 1, state.total)
    try:
        _summarize(model_name, limits, chat, state, span)
    except AgentRequestError as exc:
        _record_usage(chat, exc.usage)
        limits.check_active()
        _final_summary_failed(chat, exc)
    except StorageError as exc:
        _final_summary_failed(chat, exc)
    except KeyboardInterrupt:
        if limits.cancelled is not None:
            raise
        chat.summary_failed = True
        chat.report("Final summary interrupted.")
    else:
        count = span[1] - span[0] + 1
        noun = "turn" if count == 1 else "turns"
        chat.report(f"Summarized {count} new {noun}.")


def _final_summary_failed(chat: ActiveChat, exc: Exception) -> None:
    chat.summary_failed = True
    chat.report(f"Warning: final summary skipped. {exc}")


def _recall_prompt(
    text: str,
    state: _SummaryState,
    limits: ModelLimits,
    chat: ActiveChat,
) -> RecalledPrompt:
    """Attach only the current session's context and matching user facts."""
    return RecalledPrompt(
        text=text,
        facts=_recalled_facts(text, limits, chat),
        summary=state.text,
        pending=_pending_turns(chat, state, limits.max_history_turns),
    )


def _pending_turns(
    chat: ActiveChat, state: _SummaryState, window: int
) -> tuple[str, ...]:
    """Read only the gap after a successful refresh or before a batch is due."""
    first, last = state.covered + 1, state.total - window
    if not window or chat.summary_failed or last < first:
        return ()
    try:
        turns = chat.store.iter_pending_turns(
            chat.user_id, chat.session_id, first, last
        )
        excerpts = [summary_transcript(turn) for turn in turns]
    except StorageError as exc:
        chat.report(f"Warning: pending context skipped. {exc}")
        return ()
    return tuple(reversed(excerpts))


def _recalled_facts(
    text: str, limits: ModelLimits, chat: ActiveChat
) -> tuple[str, ...]:
    if limits.max_recalled_memories <= 0:
        return ()
    try:
        records = list_memories(chat.store, chat.user_id)
    except StorageError as exc:
        chat.report(str(exc))
        return ()
    return tuple(select_fact_texts(text, records, limits.max_recalled_memories))


def _reply(
    model_name: str,
    prompt: RecalledPrompt,
    history: list[ModelMessage],
    limits: ModelLimits,
    chat: ActiveChat,
) -> ModelReply | None:
    """Return the reply, reporting a failed request through the caller."""
    try:
        return request_reply(model_name, chat.user_id, prompt, history, limits)
    except AgentRequestError as exc:
        _record_usage(chat, exc.usage)
        limits.check_active()
        chat.report(f"Agent request failed: {exc}")
        _save_draft(chat, prompt.text)
        return None


def _today() -> str:
    return tools.read_local_clock().date().isoformat()


def _budget_open(chat: ActiveChat) -> bool:
    """Check whether the active budgets allow another request.

    With no limit enabled nothing is read. The daily budget is checked first,
    then the session budget. If a counter cannot be determined, or an earlier
    recording failed, no request is sent.
    """
    if not (chat.budget.enabled or chat.session_budget.enabled):
        return True
    if chat.usage_untrusted:
        chat.report(UNTRUSTED_MESSAGE)
        return False
    return _daily_open(chat) and _session_open(chat)


def _daily_open(chat: ActiveChat) -> bool:
    if not chat.budget.enabled:
        return True
    try:
        used = UsageCounts(*chat.store.daily_usage(_today()))
    except (StorageError, tools.ClockReadError) as exc:
        chat.report(str(exc))
        return False
    limit = blocking_limit(used, chat.budget)
    if limit is None:
        return True
    chat.report(refusal_message(limit, used, chat.budget))
    return False


def _session_open(chat: ActiveChat) -> bool:
    if not chat.session_budget.enabled:
        return True
    try:
        used = UsageCounts(*chat.store.session_usage(chat.user_id, chat.session_id))
    except StorageError as exc:
        chat.report(str(exc))
        return False
    limit = blocking_limit(used, chat.session_budget)
    if limit is None:
        return True
    chat.report(session_refusal_message(limit, used, chat.session_budget))
    return False


def _record_usage(chat: ActiveChat, usage: UsageCounts | None) -> None:
    """Add a completed run's reported usage to each enabled set of counters."""
    if usage is None:
        return
    if chat.budget.enabled:
        _record_daily(chat, usage)
    if chat.session_budget.enabled:
        _record_session(chat, usage)


def _record_daily(chat: ActiveChat, usage: UsageCounts) -> None:
    try:
        chat.store.add_daily_usage(_today(), *usage)
    except (StorageError, tools.ClockReadError) as exc:
        chat.usage_untrusted = True
        chat.report(f"Warning: daily usage was not recorded. {exc}")


def _record_session(chat: ActiveChat, usage: UsageCounts) -> None:
    try:
        chat.store.add_session_usage(chat.user_id, chat.session_id, *usage)
    except StorageError as exc:
        chat.usage_untrusted = True
        chat.report(f"Warning: session usage was not recorded. {exc}")
