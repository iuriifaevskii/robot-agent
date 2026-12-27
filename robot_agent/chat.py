"""Conversation operations shared by typed and spoken input."""

import asyncio
import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, wait
from dataclasses import dataclass, field, replace
from enum import Enum, auto
from threading import Event
from typing import NamedTuple

from pydantic_ai.messages import ModelMessage

from robot_agent import background, tools
from robot_agent.agent import (
    SUMMARY_INSTRUCTION,
    AgentRequestError,
    InputTooLongError,
    ModelLimits,
    ModelReply,
    request_reply,
    request_summary,
)
from robot_agent.context import (
    RecalledPrompt,
    fit_summary,
    recent_turns,
    select_fact_texts,
    sendable_turns,
    shorten_turn,
    summary_char_limit,
    summary_span,
    summary_transcript,
    transcript_char_limit,
)
from robot_agent.conversation import ConversationConfigError
from robot_agent.interrupt import Interrupted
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
from robot_agent.voice_tools import Command, showing_now

SUMMARY_DISABLED = (
    "Summaries are disabled. Set AGENT_SUMMARY_AFTER_TURNS to a positive value "
    "to summarize on exit."
)
INTERRUPTED_MESSAGE = "Request interrupted. Nothing was saved for this line."
DRAFT_SAVED_MESSAGE = (
    "Saved failed input as a draft. Use /draft show or /draft discard."
)
# A failed background summary waits 1, 3, 7, then at most 15 turns.
MAX_SUMMARY_WAIT_TURNS = 15
REPORTED_SUMMARY_FAILURES = 3
FINAL_SUMMARY_WAIT_SECONDS = 30
STANDBY_WAIT_SECONDS = 8
SUMMARY_DRAIN_SECONDS = 0.5
_log = logging.getLogger(__name__)


class Problem(Enum):
    """Why the last turn has no reply. Voice turns this into a next step."""

    CONFIG = auto()
    DAILY_BUDGET = auto()
    SESSION_BUDGET = auto()
    USAGE = auto()
    TOO_LONG = auto()
    REQUEST = auto()


class _SummaryState(NamedTuple):
    """The stored summary text, its covered turn position and the saved turns."""

    text: str
    covered: int
    total: int


class SummaryOutcome(Enum):
    """Only these fixed status words may reach the registered voice log."""

    SAVED = "saved"
    PARTIAL = "partial"
    SKIPPED = "skipped"
    FAILED = "failed"


@dataclass
class _Permission:
    """Worker threads may read the face gate and stop signal, never SQLite."""

    permitted: Callable[[], bool]
    stopped: Event = field(default_factory=Event)

    def cancelled(self) -> bool:
        if not self.stopped.is_set() and not self.permitted():
            self.stopped.set()
        return self.stopped.is_set()


class _SummaryJob(NamedTuple):
    """A running summary, bound to the session and coverage it started from."""

    owner: tuple[str, str]
    covered: int
    last: int
    result: Future
    permission: _Permission | None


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
    summary_job: _SummaryJob | None = field(default=None, repr=False)
    summary_failures: int = 0
    summary_wait: int = 0
    budget: DailyBudget = NO_BUDGET
    session_budget: SessionBudget = NO_SESSION_BUDGET
    usage_untrusted: bool = False
    save_failed_input: bool = False
    missing_config: tuple[str, ...] = ()
    problem: Problem | None = None
    draft_saved: bool = False
    summary_permitted: Callable[[], bool] | None = None
    summary_report: Callable[[SummaryOutcome], None] | None = None
    summary_on_standby: bool = False
    summary_dirty: bool = False

    def reset_summary_state(self) -> None:
        """A new session does not inherit another session's backoff."""
        self.summary_dirty = False
        self.summary_wait = self.summary_failures = 0


def _provider_ready(chat: ActiveChat) -> bool:
    """Report missing provider configuration before any model work."""
    if not chat.missing_config:
        return True
    chat.problem = Problem.CONFIG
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

    A summary of older turns never delays the reply. It starts in the
    background after the turn is saved and is stored on a later call.
    A refused, failed or interrupted line saves no turn and is not retried. A
    failed or interrupted line may be kept as a draft; a refusal never changes
    the draft. Without provider configuration the line is refused first: no
    tokens are counted and no usage or draft is written.
    """
    chat.problem, chat.draft_saved = None, False
    collect_summary(chat)
    if not _provider_ready(chat) or not _budget_open(chat):
        return None
    try:
        _ = limits.style.instructions
    except ConversationConfigError as exc:
        chat.problem = Problem.CONFIG
        chat.report(str(exc))
        return None
    reply = _model_reply(model_name, text, limits, chat)
    if reply is None:
        return None
    _record_usage(chat, reply.usage)
    limits.check_active()
    needs_look = limits.object_question or (limits.offer_objects and showing_now(text))
    if needs_look and reply.text != Command("identify_object"):
        # A provider cannot supply the result of a local observation.
        return Command("clarify_object")
    if limits.recent_object and isinstance(reply.text, str):
        # Prose may echo a private label. Charge usage but keep this exchange
        # out of SQLite, outgoing history and automatic summaries.
        return reply.text
    chat.store.append_turn(chat.user_id, chat.session_id, reply.produced)
    chat.history = reply.history
    collect_summary(chat)
    if isinstance(reply.text, str):
        chat.summary_dirty = True
    _start_summary(model_name, limits, chat)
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
        state, outgoing = _summary_context(limits, chat)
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
        chat.problem = Problem.REQUEST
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
    chat.draft_saved = True
    chat.report(DRAFT_SAVED_MESSAGE)


def _summary_context(
    limits: ModelLimits,
    chat: ActiveChat,
) -> tuple[_SummaryState, list[ModelMessage]]:
    """Return stored summary coverage and the turns to send.

    With summaries off, nothing is read and the history is unchanged. A summary
    saved under a higher input limit is shortened for this request only.
    """
    if limits.summary_after_turns <= 0:
        return _SummaryState("", 0, 0), chat.history
    try:
        state = _summary_state(chat, limits)
    except StorageError as exc:
        chat.report(f"Warning: {exc}")
        return _SummaryState("", 0, 0), chat.history
    count = sendable_turns(state.total, limits.max_history_turns, state.covered)
    return state, recent_turns(chat.history, count)


def _summary_state(chat: ActiveChat, limits: ModelLimits) -> _SummaryState:
    stored = chat.store.load_summary(chat.user_id, chat.session_id)
    total = chat.store.turn_count(chat.user_id, chat.session_id)
    if stored is None:
        return _SummaryState("", 0, total)
    size = summary_char_limit(limits.max_request_input_tokens)
    return _SummaryState(fit_summary(stored[0], size), stored[1], total)


def _start_summary(model_name: str, limits: ModelLimits, chat: ActiveChat) -> None:
    """Start at most one background summary when enough older turns are uncovered.

    The saved turns stay available as pending context until it is stored.
    """
    if limits.summary_after_turns <= 0 or chat.summary_job is not None:
        return
    if chat.summary_wait > 0:
        chat.summary_wait -= 1
        return
    try:
        state = _summary_state(chat, limits)
        span = summary_span(
            state.total,
            limits.max_history_turns,
            state.covered,
            limits.summary_after_turns,
        )
        if span is None or _budget_problem(chat) is not None:
            return
        transcript, last = _summary_batch(limits, chat, state, span)
    except StorageError:
        _summary_failed(chat)
        return
    permission = _Permission(chat.summary_permitted) if chat.summary_permitted else None
    if permission:
        limits.check_active()
    detached = replace(limits, runner=None, cancelled=None, on_wait=None)

    def work():
        if permission is None:
            return request_summary(model_name, state.text, transcript, detached)
        with asyncio.Runner() as runner:
            guarded = replace(detached, runner=runner, cancelled=permission.cancelled)
            guarded.check_active()
            return request_summary(model_name, state.text, transcript, guarded)

    chat.summary_job = _SummaryJob(
        (chat.user_id, chat.session_id),
        state.covered,
        last,
        background.start(work),
        permission,
    )


def _summary_batch(
    limits: ModelLimits,
    chat: ActiveChat,
    state: _SummaryState,
    span: tuple[int, int],
) -> tuple[str, int]:
    """Read whole turns, oldest first, until one request is full.

    Return the transcript and the last position it covers. The first turn is
    always included, shortened when it alone exceeds the request.
    """
    room = transcript_char_limit(
        limits.max_request_input_tokens,
        len(state.text) + len(SUMMARY_INSTRUCTION),
        chat.summary_failures,
    )
    parts: list[str] = []
    first, last = span
    for position in range(first, last + 1):
        turn = chat.store.load_turns(chat.user_id, chat.session_id, position, position)
        text = summary_transcript(turn)
        if parts and len(text) > room:
            return "\n".join(parts), position - 1
        parts.append(shorten_turn(text, room))
        room -= len(parts[-1]) + 1
    return "\n".join(parts), last


def cancel_summary(chat: ActiveChat) -> None:
    """Revoke a verified job and drain it before the encounter goes away."""
    job = chat.summary_job
    if job is None or job.permission is None:
        return
    job.permission.stopped.set()
    # The worker polls the signal during the async call, including preflight.
    wait([job.result], timeout=SUMMARY_DRAIN_SECONDS)
    collect_summary(chat)
    if chat.summary_job is not None:
        # Cancellation is cooperative. Never let a hung transport block teardown.
        chat.usage_untrusted = True
        _status(chat, SummaryOutcome.FAILED)


def collect_summary(chat: ActiveChat) -> None:
    """Account for a completed job once, even if its result must be discarded."""
    job = chat.summary_job
    if job is None or not job.result.done():
        return
    chat.summary_job = None
    if job.result.cancelled():
        return
    current = job.owner == (chat.user_id, chat.session_id)
    error = job.result.exception()
    if error is not None:
        if isinstance(error, AgentRequestError):
            _record_usage(chat, error.usage, job.owner)
        if current and not isinstance(error, Interrupted):
            _summary_failed(chat)
        return
    text, usage = job.result.result()
    _record_usage(chat, usage, job.owner)
    if job.permission and (job.permission.cancelled() or not current):
        _status(chat, SummaryOutcome.SKIPPED)
        return
    _commit_summary(chat, job, text, current=current)


def _commit_summary(
    chat: ActiveChat, job: _SummaryJob, text: str, *, current: bool
) -> None:
    try:
        if not chat.store.save_summary(*job.owner, text, job.last, job.covered):
            _status(chat, SummaryOutcome.SKIPPED)
            return
    except StorageError:
        if current:
            _summary_failed(chat)
        return
    if current:
        chat.summary_failures = chat.summary_wait = 0
    _status(chat, SummaryOutcome.SAVED)


def _status(
    chat: ActiveChat, outcome: SummaryOutcome, detail: str = ""
) -> SummaryOutcome:
    if chat.summary_report:
        chat.summary_report(outcome)
    elif detail:
        chat.report(detail)
    return outcome


def _summary_failed(chat: ActiveChat) -> None:
    """Back off without exposing provider errors, which can include user text."""
    chat.summary_failures += 1
    pause = 2 ** min(chat.summary_failures, 4) - 1
    chat.summary_wait = min(pause, MAX_SUMMARY_WAIT_TURNS)
    _log.info("Summary postponed for %d turns", chat.summary_wait)
    if chat.summary_report or chat.summary_failures == REPORTED_SUMMARY_FAILURES:
        _status(chat, SummaryOutcome.FAILED, "Warning: summaries keep failing.")


def standby_summary(model_name: str, limits: ModelLimits, chat: ActiveChat) -> None:
    """At most one extra request on a natural voice boundary with new dialogue."""
    dirty, chat.summary_dirty = chat.summary_dirty, False
    if not (dirty and chat.summary_on_standby and limits.summary_after_turns > 0):
        return
    deadline = time.monotonic() + STANDBY_WAIT_SECONDS

    def cancelled() -> bool:
        limits.check_active()
        if time.monotonic() >= deadline:
            raise TimeoutError
        return False

    with asyncio.Runner() as runner:
        guarded = replace(
            limits, runner=limits.runner or runner, cancelled=cancelled, on_wait=None
        )
        final_summary(model_name, guarded, chat, automatic=True)


def final_summary(
    model_name: str, limits: ModelLimits, chat: ActiveChat, *, automatic: bool = False
) -> SummaryOutcome:
    """Settle rolling work, then cover at most one new batch, including recent turns."""
    if limits.summary_after_turns <= 0:
        return _status(chat, SummaryOutcome.SKIPPED, SUMMARY_DISABLED)
    try:
        limits.check_active()
        if not _summary_settled(limits, chat):
            return _status(
                chat,
                SummaryOutcome.SKIPPED,
                "Final summary skipped. An earlier summary is still running.",
            )
        if automatic and chat.summary_wait:
            return _status(chat, SummaryOutcome.SKIPPED)
        return _final_summary(model_name, limits, chat)
    except AgentRequestError as exc:
        _record_usage(chat, exc.usage)
        warning = "Warning: final summary skipped."
    except StorageError as exc:
        warning = f"Warning: final summary skipped. {exc}"
    except TimeoutError:
        warning = "Final summary timed out."
    except KeyboardInterrupt:
        if limits.cancelled is not None:
            raise
        warning = "Final summary interrupted."
    return _status(chat, SummaryOutcome.FAILED, warning)


def _summary_settled(limits: ModelLimits, chat: ActiveChat) -> bool:
    deadline = time.monotonic() + FINAL_SUMMARY_WAIT_SECONDS
    while chat.summary_job and not chat.summary_job.result.done():
        limits.check_active()
        if time.monotonic() >= deadline:
            return False
        wait([chat.summary_job.result], timeout=0.05)
    collect_summary(chat)
    return True


def _final_summary(
    model_name: str, limits: ModelLimits, chat: ActiveChat
) -> SummaryOutcome:
    state = _summary_state(chat, limits)
    new_turns = state.total - state.covered
    if new_turns < limits.summary_after_turns:
        return _status(
            chat,
            SummaryOutcome.SKIPPED,
            f"Too few new turns to summarize: {max(new_turns, 0)} of "
            f"{limits.summary_after_turns} needed.",
        )
    if chat.missing_config:
        if not chat.summary_report:
            _provider_ready(chat)
        return _status(chat, SummaryOutcome.SKIPPED)
    if problem := _budget_problem(chat):
        return _status(chat, SummaryOutcome.SKIPPED, problem[1])
    span = (state.covered + 1, state.total)
    transcript, last = _summary_batch(limits, chat, state, span)
    limits.check_active()
    try:
        text, usage = request_summary(model_name, state.text, transcript, limits)
    except (asyncio.CancelledError, RuntimeError, OSError, ValueError) as exc:
        # An access check can interrupt the provider. Keep that signal intact.
        limits.check_active()
        raise AgentRequestError("Final summary unavailable.") from exc
    _record_usage(chat, usage)
    limits.check_active()
    owner = chat.user_id, chat.session_id
    if not chat.store.save_summary(*owner, text, last, state.covered):
        return _status(chat, SummaryOutcome.SKIPPED, "Summary coverage changed.")
    count = last - state.covered
    noun = "turn" if count == 1 else "turns"
    rest = f" {state.total - last} more did not fit." if last < state.total else ""
    outcome = SummaryOutcome.PARTIAL if rest else SummaryOutcome.SAVED
    return _status(chat, outcome, f"Summarized {count} new {noun}.{rest}")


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
    """Read the saved turns that neither the summary nor recent history covers."""
    first, last = state.covered + 1, state.total - window
    if not window or last < first:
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
        too_long = isinstance(exc, InputTooLongError)
        chat.problem = Problem.TOO_LONG if too_long else Problem.REQUEST
        chat.report(f"Agent request failed: {exc}")
        _save_draft(chat, prompt.text)
        return None


def _today() -> str:
    return tools.read_local_clock().date().isoformat()


def _budget_open(chat: ActiveChat) -> bool:
    """Report why the active budgets block a request, if they do."""
    blocked = _budget_problem(chat)
    if blocked is None:
        return True
    chat.problem, message = blocked
    chat.report(message)
    return False


def _budget_problem(chat: ActiveChat) -> tuple[Problem, str] | None:
    """Return why another request is not allowed, or None when it is.

    With no limit enabled nothing is read. The daily budget is checked first,
    then the session budget. If a counter cannot be determined, or an earlier
    recording failed, no request is sent.
    """
    if not (chat.budget.enabled or chat.session_budget.enabled):
        return None
    if chat.usage_untrusted:
        return Problem.USAGE, UNTRUSTED_MESSAGE
    try:
        return _daily_problem(chat) or _session_problem(chat)
    except (StorageError, tools.ClockReadError) as exc:
        return Problem.USAGE, str(exc)


def _daily_problem(chat: ActiveChat) -> tuple[Problem, str] | None:
    if not chat.budget.enabled:
        return None
    used = UsageCounts(*chat.store.daily_usage(_today()))
    limit = blocking_limit(used, chat.budget)
    if limit is None:
        return None
    return Problem.DAILY_BUDGET, refusal_message(limit, used, chat.budget)


def _session_problem(chat: ActiveChat) -> tuple[Problem, str] | None:
    if not chat.session_budget.enabled:
        return None
    used = UsageCounts(*chat.store.session_usage(chat.user_id, chat.session_id))
    limit = blocking_limit(used, chat.session_budget)
    if limit is None:
        return None
    message = session_refusal_message(limit, used, chat.session_budget)
    return Problem.SESSION_BUDGET, message


def _record_usage(
    chat: ActiveChat,
    usage: UsageCounts | None,
    owner: tuple[str, str] | None = None,
) -> None:
    """Add a completed run's reported usage to each enabled set of counters.

    owner is the session that made the request when it is not the selected one.
    """
    if usage is None:
        return
    if chat.budget.enabled:
        _record_daily(chat, usage)
    if chat.session_budget.enabled:
        _record_session(chat, usage, owner or (chat.user_id, chat.session_id))


def _record_daily(chat: ActiveChat, usage: UsageCounts) -> None:
    try:
        chat.store.add_daily_usage(_today(), *usage)
    except (StorageError, tools.ClockReadError) as exc:
        chat.usage_untrusted = True
        chat.report(f"Warning: daily usage was not recorded. {exc}")


def _record_session(
    chat: ActiveChat, usage: UsageCounts, owner: tuple[str, str]
) -> None:
    try:
        chat.store.add_session_usage(*owner, *usage)
    except StorageError as exc:
        chat.usage_untrusted = True
        chat.report(f"Warning: session usage was not recorded. {exc}")
