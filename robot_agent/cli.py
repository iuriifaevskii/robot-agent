import asyncio
import os
import sys
from contextlib import closing, contextmanager
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import NamedTuple

from dotenv import load_dotenv

from robot_agent import tools
from robot_agent.agent import (
    DEFAULT_MAX_MODEL_REQUESTS,
    REQUEST_LIMIT_SETTING,
    ModelLimits,
)
from robot_agent.chat import ActiveChat, collect_summary, complete_turn, final_summary
from robot_agent.commands import Conversation, switch_profile
from robot_agent.conversation import ConversationStyle
from robot_agent.eyes import eye_session
from robot_agent.identity import (
    InvalidDisplayName,
    UserProfile,
    create_profile,
    list_profiles,
    resolve_user,
)
from robot_agent.interrupt import Interrupted
from robot_agent.memory import (
    MemoryRecord,
    delete_memory,
    list_memories,
    save_memory,
    search_memories,
    update_memory,
)
from robot_agent.mouth import mouth_playback, mouth_player
from robot_agent.neck import neck_session
from robot_agent.sessions import (
    create_session,
    list_sessions,
    open_session,
    resume_session,
)
from robot_agent.spoken import LISTENING, STANDBY, WAITING
from robot_agent.storage import ConversationStore, StorageError, connect
from robot_agent.usage import (
    MAX_REQUESTS_SETTING,
    MAX_SESSION_REQUESTS_SETTING,
    MAX_SESSION_TOKENS_SETTING,
    MAX_TOKENS_SETTING,
    NO_BUDGET,
    NO_SESSION_BUDGET,
    DailyBudget,
    SessionBudget,
)
from robot_agent.voice import (
    DEFAULT_PIPER_MODEL,
    DEFAULT_WHISPER_MODEL,
    LocalVoice,
    VoiceError,
)
from robot_agent.voice_loop import DEFAULT_WAKE, VoiceLoop, short_command

REQUIRED_ENV = ("OPENAI_API_KEY", "OPENAI_MODEL")
DEFAULT_DATABASE_PATH = "robot-agent.sqlite3"
EXIT_COMMAND = "/exit"
EXIT_SUMMARIZE_COMMAND = "/exit --summarize"
NEW_COMMAND = "/new"
SESSIONS_COMMAND = "/sessions"
RESUME_COMMAND = "/resume"
TIME_COMMAND = "/time"
HELP_COMMAND = "/help"
HELP_USAGE = "Usage: /help"
HELP_TEXT = "\n".join(
    [
        "Local commands (no model request):",
        "  /new                      start a new session",
        "  /sessions                 list your sessions",
        "  /resume <session_id>      resume one of your sessions",
        "  /time                     print the local time",
        "  /memory save <text> | list | search <query>",
        "          | update <id> <text> | delete <id>",
        "  /user create <display name> | list | use <user_id>",
        "  /draft show | discard     the saved failed-input draft",
        "  /exit [--summarize]       leave the chat",
        "  /help                     show this list",
        "To chat about a line that starts with a slash, put a space or text before it.",
    ]
)
UNKNOWN_COMMAND = "Unknown command: {name}. Type /help to list the commands."
NEW_USAGE = "Usage: /new"
TIME_USAGE = "Usage: /time"
SESSIONS_USAGE = "Usage: /sessions"
RESUME_USAGE = "Usage: /resume <session_id>"
MEMORY_COMMAND = "/memory"
MEMORY_USAGE = (
    "Usage: /memory save <text> | list | search <query> | "
    "update <id> <text> | delete <id>"
)
USER_COMMAND = "/user"
USER_USAGE = "Usage: /user create <display name> | list | use <user_id>"
USER_CREATE_USAGE = "Usage: /user create <display name>"
USER_UNAVAILABLE = "That user is not available."
NO_MEMORIES = "No saved facts."
NO_MEMORY_MATCHES = "No matching facts."
DRAFT_COMMAND = "/draft"
DRAFT_USAGE = "Usage: /draft show | discard"
NO_DRAFT = "No saved draft."
DRAFT_DISCARDED = "Draft discarded."
SAVE_FAILED_INPUT_SETTING = "AGENT_SAVE_FAILED_INPUT"


class _ChatSettings(NamedTuple):
    daily: DailyBudget = NO_BUDGET
    session: SessionBudget = NO_SESSION_BUDGET
    drafts: bool = False


_DEFAULT_CHAT = _ChatSettings()


def _chat_settings() -> _ChatSettings:
    return _ChatSettings(_daily_budget(), _session_budget(), _save_failed_input())


class _LimitSpec(NamedTuple):
    name: str
    default: int
    minimum: int
    maximum: int | None
    description: str


_LIMIT_SPECS = (
    _LimitSpec("AGENT_MAX_HISTORY_TURNS", 6, 0, None, "a non-negative integer"),
    _LimitSpec(
        "AGENT_MAX_REQUEST_INPUT_TOKENS",
        4096,
        1,
        None,
        "a positive integer",
    ),
    _LimitSpec("AGENT_MAX_OUTPUT_TOKENS", 256, 1, None, "a positive integer"),
    _LimitSpec(
        "AGENT_MAX_RECALLED_MEMORIES",
        0,
        0,
        3,
        "an integer from 0 through 3",
    ),
    _LimitSpec("AGENT_SUMMARY_AFTER_TURNS", 0, 0, None, "a non-negative integer"),
    _LimitSpec(
        REQUEST_LIMIT_SETTING,
        DEFAULT_MAX_MODEL_REQUESTS,
        1,
        None,
        "a positive integer",
    ),
)

_BUDGET_SPECS = (
    _LimitSpec(MAX_REQUESTS_SETTING, 0, 0, None, "a non-negative integer"),
    _LimitSpec(MAX_TOKENS_SETTING, 0, 0, None, "a non-negative integer"),
)

_SESSION_BUDGET_SPECS = (
    _LimitSpec(MAX_SESSION_REQUESTS_SETTING, 0, 0, None, "a non-negative integer"),
    _LimitSpec(MAX_SESSION_TOKENS_SETTING, 0, 0, None, "a non-negative integer"),
)

_SAVE_FAILED_INPUT_SPEC = _LimitSpec(SAVE_FAILED_INPUT_SETTING, 0, 0, 1, "0 or 1")


def _report(message: str) -> None:
    print(message, file=sys.stderr)


def _mode(*, voice: bool, registered: bool, pi: bool) -> str:
    if registered:
        return "robot"
    if voice:
        return "voice"
    mode = os.getenv("AGENT_MODE", "voice" if pi else "text").strip().lower()
    allowed = ("voice", "robot") if pi else ("text", "voice", "robot")
    if mode not in allowed:
        _report(f"Invalid AGENT_MODE. Choose one of {', '.join(allowed)}.")
        raise SystemExit(1)
    return mode


def main(*, voice: bool = False, registered: bool = False, pi: bool = False) -> None:
    load_dotenv()
    # pydantic-ai prints a startup banner on the first request; hide it unless
    # the operator already set the variable.
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    mode = _mode(voice=voice, registered=registered, pi=pi)
    limits = _request_limits(voice=mode != "text")
    if mode == "robot":
        _registered_voice(limits)
        return
    settings = _chat_settings()
    profile = resolve_user()
    try:
        chat = _open_chat(profile, limits.max_history_turns, settings)
        chat.missing_config = _missing_env()
        model_name = os.getenv("OPENAI_MODEL", "")
        if mode == "voice":
            _voice_chat(model_name, limits, chat)
        else:
            run_chat(model_name, limits, chat)
        collect_summary(chat)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc


def run_chat(model_name: str, limits: ModelLimits, chat: ActiveChat) -> None:
    """Read lines until /exit or end of input.

    Session, memory, user profile, /draft and /time commands run locally. Each
    successful model turn is stored before its reply is printed. A failed or
    interrupted model request saves no turn and returns to the prompt; with
    AGENT_SAVE_FAILED_INPUT=1 its line is kept as a draft. When OPENAI_API_KEY
    or OPENAI_MODEL is missing, an ordinary line only reports the missing
    names and returns to the prompt. Ctrl+C at the prompt ends the chat.
    At most limits.max_history_turns complete turns are sent next. Matching
    saved facts and a session summary may be attached to an ordinary request,
    and the stored turn keeps the original line.
    """
    while True:
        line = _read_line()
        if line is None:
            return
        if _turn(model_name, line, limits, chat):
            return


def _open_chat(
    profile: UserProfile,
    history_limit: int,
    settings: _ChatSettings = _DEFAULT_CHAT,
    *,
    store: ConversationStore | None = None,
) -> ActiveChat:
    if store is None:
        store = connect(_database_path())
    session_id = open_session(store, profile.user_id, profile.display_name)
    history = store.load_recent(profile.user_id, session_id, history_limit)
    return ActiveChat(
        profile.user_id,
        profile.display_name,
        session_id,
        history,
        store,
        report=_report,
        budget=settings.daily,
        session_budget=settings.session,
        save_failed_input=settings.drafts,
    )


def _missing_env() -> tuple[str, ...]:
    return tuple(name for name in REQUIRED_ENV if not os.getenv(name))


def _request_limits(*, voice: bool = False) -> ModelLimits:
    values = {spec.name: _parse_limit(spec) for spec in _LIMIT_SPECS}
    return ModelLimits(
        max_history_turns=values["AGENT_MAX_HISTORY_TURNS"],
        max_request_input_tokens=values["AGENT_MAX_REQUEST_INPUT_TOKENS"],
        max_output_tokens=values["AGENT_MAX_OUTPUT_TOKENS"],
        max_recalled_memories=values["AGENT_MAX_RECALLED_MEMORIES"],
        summary_after_turns=values["AGENT_SUMMARY_AFTER_TURNS"],
        max_model_requests=values[REQUEST_LIMIT_SETTING],
        style=ConversationStyle(
            os.getenv("AGENT_REPLY_LANGUAGE", "uk"),
            os.getenv("AGENT_STYLE_FILE", ""),
            voice=voice,
        ),
    )


def _daily_budget() -> DailyBudget:
    max_requests, max_tokens = (_parse_limit(spec) for spec in _BUDGET_SPECS)
    return DailyBudget(max_requests, max_tokens)


def _session_budget() -> SessionBudget:
    max_requests, max_tokens = (_parse_limit(spec) for spec in _SESSION_BUDGET_SPECS)
    return SessionBudget(max_requests, max_tokens)


def _save_failed_input() -> bool:
    return bool(_parse_limit(_SAVE_FAILED_INPUT_SPEC))


def _parse_limit(spec: _LimitSpec) -> int:
    raw = os.getenv(spec.name)
    if raw is None:
        return spec.default
    value = _integer_setting(raw, spec)
    if not _in_range(value, spec):
        _invalid_limit(spec)
    return value


def _in_range(value: int, spec: _LimitSpec) -> bool:
    if value < spec.minimum:
        return False
    return spec.maximum is None or value <= spec.maximum


def _integer_setting(raw: str, spec: _LimitSpec) -> int:
    try:
        return int(raw.strip())
    except ValueError:
        _invalid_limit(spec)


def _invalid_limit(spec: _LimitSpec) -> None:
    print(
        f"Invalid configuration: {spec.name} must be {spec.description}.",
        file=sys.stderr,
    )
    raise SystemExit(1)


def _database_path() -> Path:
    raw = os.getenv("AGENT_DB_PATH", DEFAULT_DATABASE_PATH).strip()
    if not raw:
        raw = DEFAULT_DATABASE_PATH
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    return Path.cwd() / path


def _read_line() -> str | None:
    try:
        return input()
    except (EOFError, KeyboardInterrupt):
        return None


def _turn(
    model_name: str,
    line: str,
    limits: ModelLimits,
    chat: ActiveChat,
) -> bool:
    """Handle one line. Return whether the chat should stop."""
    text = line.strip()
    if not text:
        return False
    if text == EXIT_COMMAND:
        return True
    if text == EXIT_SUMMARIZE_COMMAND:
        final_summary(model_name, limits, chat)
        return True
    if _local_command(text, limits, chat):
        return False
    if line.startswith("/"):
        print(UNKNOWN_COMMAND.format(name=text.split()[0]), file=sys.stderr)
        return False
    reply = complete_turn(model_name, text, limits, chat)
    if reply is not None:
        print(reply)
    return False


def _local_command(text: str, limits: ModelLimits, chat: ActiveChat) -> bool:
    """Run a local command. Return whether the line was one."""
    return (
        _session_command(text, limits, chat)
        or _memory_command(text, chat)
        or _user_command(text, limits, chat)
        or _draft_command(text, chat)
        or _time_command(text)
        or _help_command(text)
    )


def _session_command(text: str, limits: ModelLimits, chat: ActiveChat) -> bool:
    """Run a local session command. Return whether the line was one.

    Invalid arguments print usage and leave the current session active.
    These commands do not call the model or record a turn.
    """
    name, args = _command_parts(text)
    if name == NEW_COMMAND:
        _new_session(args, chat)
        return True
    if name == SESSIONS_COMMAND:
        _list_sessions(args, chat)
        return True
    if name == RESUME_COMMAND:
        _resume_session(args, limits, chat)
        return True
    return False


def _time_command(text: str) -> bool:
    """Print the local time. Return whether the line was /time.

    This does not call the model, read storage or usage, or record a turn.
    """
    name, args = _command_parts(text)
    if name != TIME_COMMAND:
        return False
    if args:
        print(TIME_USAGE, file=sys.stderr)
        return True
    try:
        timestamp = tools.current_local_time()
    except tools.ClockReadError as exc:
        print(str(exc), file=sys.stderr)
        return True
    print(timestamp)
    return True


def _help_command(text: str) -> bool:
    """Print the local command list. Return whether the line was /help."""
    name, args = _command_parts(text)
    if name != HELP_COMMAND:
        return False
    if args:
        print(HELP_USAGE, file=sys.stderr)
    else:
        print(HELP_TEXT)
    return True


def _draft_command(text: str, chat: ActiveChat) -> bool:
    """Show or discard the saved failed-input draft for the active session.

    These commands run locally without calling the model or touching usage.
    """
    name, args = _command_parts(text)
    if name != DRAFT_COMMAND:
        return False
    if args == ["show"]:
        _show_draft(chat)
    elif args == ["discard"]:
        _discard_draft(chat)
    else:
        print(DRAFT_USAGE, file=sys.stderr)
    return True


def _show_draft(chat: ActiveChat) -> None:
    try:
        draft = chat.store.load_draft(chat.user_id, chat.session_id)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    print(NO_DRAFT if draft is None else draft)


def _discard_draft(chat: ActiveChat) -> None:
    try:
        removed = chat.store.delete_draft(chat.user_id, chat.session_id)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    print(DRAFT_DISCARDED if removed else NO_DRAFT)


def _command_parts(text: str) -> tuple[str, list[str]]:
    parts = text.split()
    return parts[0], parts[1:]


def _new_session(args: list[str], chat: ActiveChat) -> None:
    if args:
        print(NEW_USAGE, file=sys.stderr)
        return
    try:
        session_id = create_session(chat.store, chat.user_id, chat.display_name)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    chat.session_id = session_id
    chat.history = []
    print(session_id)


def _list_sessions(args: list[str], chat: ActiveChat) -> None:
    if args:
        print(SESSIONS_USAGE, file=sys.stderr)
        return
    try:
        found = list_sessions(chat.store, chat.user_id)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    for record in found:
        print(_session_line(record.session_id, record.created_at, chat))


def _resume_session(
    args: list[str],
    limits: ModelLimits,
    chat: ActiveChat,
) -> None:
    if len(args) != 1:
        print(RESUME_USAGE, file=sys.stderr)
        return
    try:
        history = resume_session(
            chat.store,
            chat.user_id,
            args[0],
            limits.max_history_turns,
        )
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    chat.session_id = args[0]
    chat.history = history
    print(args[0])


def _user_command(text: str, limits: ModelLimits, chat: ActiveChat) -> bool:
    """Run a local profile command. Return whether the line was one.

    Invalid forms print usage and change nothing. These commands do not call
    the model, touch usage counters or record a turn.
    """
    if text.split(maxsplit=1)[0] != USER_COMMAND:
        return False
    _run_user(text[len(USER_COMMAND) :].strip(), limits, chat)
    return True


def _run_user(remainder: str, limits: ModelLimits, chat: ActiveChat) -> None:
    if not remainder:
        print(USER_USAGE, file=sys.stderr)
        return
    name, payload = _split_payload(remainder)
    if name == "create":
        _create_user(payload, chat)
    elif name == "list":
        _list_users(payload, chat)
    elif name == "use":
        _use_user(payload, limits, chat)
    else:
        print(USER_USAGE, file=sys.stderr)


def _create_user(payload: str, chat: ActiveChat) -> None:
    if not payload:
        print(USER_CREATE_USAGE, file=sys.stderr)
        return
    try:
        user_id = create_profile(chat.store, payload)
    except (InvalidDisplayName, StorageError) as exc:
        print(str(exc), file=sys.stderr)
        return
    print(user_id)


def _list_users(payload: str, chat: ActiveChat) -> None:
    if payload:
        print(USER_USAGE, file=sys.stderr)
        return
    try:
        found = list_profiles(chat.store)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    for profile in found:
        marker = " (active)" if profile.user_id == chat.user_id else ""
        print(f"{profile.user_id} {profile.display_name}{marker}")


def _use_user(payload: str, limits: ModelLimits, chat: ActiveChat) -> None:
    """Switch the chat to a stored profile and its own session and history.

    The chat changes only after the target's session and history have loaded.
    The previous user's data is not modified.
    """
    if len(payload.split()) != 1:
        print(USER_USAGE, file=sys.stderr)
        return
    try:
        switch_profile(chat, payload, limits.max_history_turns)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    print(chat.user_id)


def _session_line(session_id: str, created_at: str, chat: ActiveChat) -> str:
    if session_id == chat.session_id:
        return f"{session_id} {created_at} active"
    return f"{session_id} {created_at}"


def _memory_command(text: str, chat: ActiveChat) -> bool:
    """Run a local memory command. Return whether the line was one.

    Invalid forms print usage and leave saved facts unchanged.
    These commands do not call the model or record a turn.
    """
    if text.split(maxsplit=1)[0] != MEMORY_COMMAND:
        return False
    _run_memory(text[len(MEMORY_COMMAND) :].lstrip(), chat)
    return True


def _run_memory(remainder: str, chat: ActiveChat) -> None:
    if not remainder:
        print(MEMORY_USAGE, file=sys.stderr)
        return
    name, payload = _split_payload(remainder)
    handler = _MEMORY_HANDLERS.get(name)
    if handler is None:
        print(MEMORY_USAGE, file=sys.stderr)
        return
    handler(payload, chat)


def _split_payload(remainder: str) -> tuple[str, str]:
    parts = remainder.split(maxsplit=1)
    if len(parts) == 1:
        return parts[0], ""
    return parts[0], parts[1]


def _save_memory(payload: str, chat: ActiveChat) -> None:
    if not payload:
        print(MEMORY_USAGE, file=sys.stderr)
        return
    try:
        memory_id = save_memory(
            chat.store,
            chat.user_id,
            chat.display_name,
            payload,
        )
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    print(memory_id)


def _list_memories(payload: str, chat: ActiveChat) -> None:
    if payload:
        print(MEMORY_USAGE, file=sys.stderr)
        return
    try:
        found = list_memories(chat.store, chat.user_id)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    _print_memories(found, NO_MEMORIES)


def _search_memories(payload: str, chat: ActiveChat) -> None:
    if not payload:
        print(MEMORY_USAGE, file=sys.stderr)
        return
    try:
        found = search_memories(chat.store, chat.user_id, payload)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    _print_memories(found, NO_MEMORY_MATCHES)


def _update_memory(payload: str, chat: ActiveChat) -> None:
    target = _update_target(payload)
    if target is None:
        print(MEMORY_USAGE, file=sys.stderr)
        return
    memory_id, text = target
    try:
        update_memory(chat.store, chat.user_id, memory_id, text)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    print(f"Updated {memory_id}.")


def _delete_memory(payload: str, chat: ActiveChat) -> None:
    if len(payload.split()) != 1:
        print(MEMORY_USAGE, file=sys.stderr)
        return
    try:
        delete_memory(chat.store, chat.user_id, payload)
    except StorageError as exc:
        print(str(exc), file=sys.stderr)
        return
    print(f"Deleted {payload}.")


def _update_target(payload: str) -> tuple[str, str] | None:
    parts = payload.split(maxsplit=1)
    if len(parts) != 2 or not parts[1]:
        return None
    return parts[0], parts[1]


def _print_memories(found: list[MemoryRecord], empty_message: str) -> None:
    if not found:
        print(empty_message)
        return
    for record in found:
        print(f"{record.memory_id} {record.text}")


_MEMORY_HANDLERS = {
    "save": _save_memory,
    "list": _list_memories,
    "search": _search_memories,
    "update": _update_memory,
    "delete": _delete_memory,
}


def _show(message: str) -> None:
    print(message, flush=True)


def _flag(name: str, *, default: int = 0) -> bool:
    return bool(_parse_limit(_LimitSpec(name, default, 0, 1, "0 or 1")))


def _voice_models():
    return (
        Path(os.getenv("AGENT_WHISPER_MODEL") or DEFAULT_WHISPER_MODEL).expanduser(),
        Path(os.getenv("AGENT_PIPER_MODEL") or DEFAULT_PIPER_MODEL).expanduser(),
        os.getenv("AGENT_STT_LANGUAGE", "uk").strip() or "uk",
    )


def _eyes(mouth: str):
    return eye_session(os.getenv("AGENT_EYES_PORT", "").strip(), mouth, _report)


def _voice_chat(model_name: str, limits: ModelLimits, chat: ActiveChat) -> None:
    device = os.getenv("AGENT_MOUTH_PORT", "").strip()
    limits = replace(limits, voice_profiles=_flag("AGENT_VOICE_PROFILES"))
    models = _voice_models()
    try:
        if _flag("AGENT_HANDS_FREE"):
            voice = LocalVoice(*models)
            voice.check()
            _hands_free(voice, device, Conversation(chat, limits, model_name))
        else:
            with (
                _eyes(device) as eyes,
                mouth_playback(device, _report, eyes) as playback,
            ):
                voice = LocalVoice(*models, playback, eyes)
                voice.check()
                dialog = Conversation(chat, limits, model_name)
                VoiceLoop(voice, dialog, _show).manual(_read_line)
    except VoiceError as exc:
        _report(str(exc))
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        _report("Voice stopped.")


def _audio_route():
    from robot_agent.audio_routing import AudioRoute

    return AudioRoute(
        os.getenv("AGENT_AUDIO_AEC", "local").strip().lower(),
        os.getenv("AGENT_AUDIO_INPUT_DEVICE", "").strip(),
        os.getenv("AGENT_AUDIO_OUTPUT_DEVICE", "").strip(),
    )


@contextmanager
def _audio_environment(route):
    """Select the paired Pulse endpoints before PortAudio discovers devices."""
    if route.aec != "pipewire":
        yield
        return
    previous = {name: os.getenv(name) for name in ("PULSE_SOURCE", "PULSE_SINK")}
    try:
        os.environ["PULSE_SOURCE"] = route.input_device
        os.environ["PULSE_SINK"] = route.output_device
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextmanager
def _duplex(engine, device):
    route = _audio_route()
    with _audio_environment(route), _audio_session(engine, device, route) as session:
        yield session


@contextmanager
def _audio_session(engine, device, route):
    try:
        import_module("onnxruntime")
        import_module("sounddevice")

        from robot_agent.detection import DEFAULT_MIN_SPEECH_MS, DEFAULT_VAD, Detection
        from robot_agent.duplex import DuplexVoice, microphone
    except (ImportError, OSError) as exc:
        raise VoiceError(
            "Install requirements-duplex.txt and PortAudio or set AGENT_HANDS_FREE=0."
        ) from exc
    aliases = os.getenv("AGENT_WAKE_WORDS", DEFAULT_WAKE)
    if not aliases.strip(" ,"):
        raise VoiceError("Set at least one name in AGENT_WAKE_WORDS.")
    model = Path(os.getenv("AGENT_VAD_MODEL") or DEFAULT_VAD).expanduser()
    idle = _parse_limit(_LimitSpec("AGENT_IDLE_SECONDS", 30, 3, 600, "3 to 600"))
    try:
        config = Detection(
            float(os.getenv("AGENT_VAD_THRESHOLD", "0.5")),
            int(os.getenv("AGENT_VAD_SILENCE_MS", "600")),
            int(os.getenv("AGENT_VAD_MIN_SPEECH_MS", str(DEFAULT_MIN_SPEECH_MS))),
            int(os.getenv("AGENT_VAD_PRE_ROLL_MS", "256")),
        )
    except ValueError as exc:
        raise VoiceError("Invalid numeric VAD setting. See .env.example.") from exc
    with (
        asyncio.Runner() as runner,
        _eyes(device) as eyes,
        mouth_player(device, _report) as player,
        microphone(config, model, route) as capture,
    ):
        voice = DuplexVoice(
            engine,
            capture,
            player,
            lambda text, spoken: short_command(text, spoken, aliases),
            _report,
        )
        voice.eyes = eyes
        voice.fixed = (WAITING, LISTENING, STANDBY)
        try:
            # The cue is useful only if it can start at once.
            voice.prepare(WAITING)
        except (Interrupted, VoiceError):
            _report("The waiting cue is not ready yet. Voice will continue.")
        _report(f"Hands-free audio: {route.aec} echo cancellation.")
        try:
            yield voice, runner, aliases, idle
        finally:
            _report(str(capture.stats))


def _hands_free(engine, device, dialog):
    controls = _local_controls(engine.language)
    with _duplex(engine, device) as (voice, runner, aliases, idle):
        if controls:
            voice.enable_controls(controls)
        dialog.limits = replace(
            dialog.limits, runner=runner, cancelled=voice.capture.cancelled
        )
        VoiceLoop(voice, dialog, _show).hands_free(aliases, idle)


def _speech_provider():
    from robot_agent.cloud_stt import cloud_stt

    client = cloud_stt(os.environ, _database_path())
    if client is None:
        return None
    if not client.available:
        reason = "missing credentials" if not client.key else "zero daily budget"
        _report(f"STT {client.provider} unavailable ({reason}). Using local Whisper.")
        return None
    _report(f"STT {client.provider} configured. Standby stays local.")
    return client


def _local_controls(language):
    from robot_agent.local_controls import DEFAULT_CONTROLS, load_controls

    if not _flag("AGENT_LOCAL_CONTROLS", default=1):
        return
    path = Path(os.getenv("AGENT_CONTROLS_MODEL") or DEFAULT_CONTROLS).expanduser()
    recognize = load_controls(path, language, _report)
    if recognize:
        _report("Using Vosk for private voice controls and short stops.")
    return recognize


def _speech_session(client, voice, controls):
    from robot_agent.speech_session import SpeechSession

    if controls:
        voice.enable_controls(controls)
    if client is None:
        return None
    return SpeechSession(client, voice)


def _registered_voice(limits: ModelLimits) -> None:
    from robot_agent.camera import PreviewError
    from robot_agent.face_watch import camera_backend
    from robot_agent.registered import RegisteredVoice, check_face_setup

    _parse_limit(_LimitSpec("AGENT_FACE_RECOGNITION", 1, 1, 1, "1 in robot mode"))
    confirmations = _flag("AGENT_VOICE_CONFIRMATIONS")
    speaker = _flag("AGENT_SPEAKER_VERIFICATION", default=1)
    objects = _flag("AGENT_OBJECT_RECOGNITION", default=1)
    index = _parse_limit(_LimitSpec("AGENT_CAMERA_INDEX", 0, 0, None, "non-negative"))
    device = os.getenv("AGENT_MOUTH_PORT", "").strip()
    settings = _chat_settings()
    try:
        client = _speech_provider()
        models = _voice_models()
        controls = _local_controls(models[2])
        check_face_setup()
        backend = camera_backend(os.getenv("AGENT_CAMERA_BACKEND", "auto"))
        engine = LocalVoice(*models)
        engine.check()
        with (
            closing(connect(_database_path())) as store,
            _duplex(engine, device) as (voice, runner, aliases, idle),
            neck_session(
                os.getenv("AGENT_NECK_PORT", "").strip(),
                (device, os.getenv("AGENT_EYES_PORT", "").strip()),
                _report,
            ) as neck_link,
        ):
            guarded = replace(
                limits,
                runner=runner,
                cancelled=voice.capture.cancelled,
                voice_profiles=False,
            )

            def open_dialog(profile: UserProfile) -> Conversation:
                chat = _open_chat(
                    profile, limits.max_history_turns, settings, store=store
                )
                chat.missing_config = _missing_env()
                # Provider exceptions can contain input and personal context.
                chat.report = lambda _: _report("Registered voice operation failed.")
                # No detached task can outlive this verified encounter.
                chat.allow_background_summary = False
                return Conversation(chat, guarded, os.getenv("OPENAI_MODEL", ""))

            _show("Registered standby. Local microphone on. Camera opens on wake.")
            RegisteredVoice(
                voice,
                store,
                open_dialog,
                index,
                camera_backend=backend,
                confirmations=confirmations,
                speaker_verification=speaker,
                object_recognition=objects,
                neck_link=neck_link,
                speech=_speech_session(client, voice, controls),
            ).run(aliases, idle)
    except (VoiceError, StorageError, PreviewError) as exc:
        _report(str(exc))
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        _report("Voice stopped.")
