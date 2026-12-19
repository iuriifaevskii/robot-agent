"""Resolve local choices and run one voice action against the current chat."""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from robot_agent import tools
from robot_agent.agent import ModelLimits
from robot_agent.chat import ActiveChat, complete_turn, final_summary
from robot_agent.identity import (
    InvalidDisplayName,
    create_profile,
    find_profile,
    list_profiles,
)
from robot_agent.memory import (
    delete_memory,
    list_memories,
    save_memory,
    search_memories,
    update_memory,
)
from robot_agent.sessions import (
    create_session,
    list_sessions,
    open_session,
    resume_session,
)
from robot_agent.storage import StorageError
from robot_agent.voice_tools import (
    Command,
    direct_request,
    normalize,
    profile_command,
    shortcut,
)

APPROVALS = frozenset({"так", "підтверджую", "yes", "confirm"})
CHOICE_SECONDS = 60
CONFIRM_SECONDS = 10
PAGE_SIZE = 5
_NUMBERS = (
    ("один", "перший", "першу", "першої", "one", "first"),
    ("два", "другий", "другу", "другої", "two", "second"),
    ("три", "третій", "третю", "третьої", "three", "third"),
    ("чотири", "четвертий", "четверту", "four", "fourth"),
    ("п'ять", "п'ятий", "п'яту", "five", "fifth"),
)
_HELP = (
    "Запитай котра година, скажи повтори, стоп, запам'ятай, покажи мої факти, "
    "зміни чи видали факт. Можеш почати нову розмову, переглянути розмови, "
    "повернутись до попередньої, прочитати чи видалити чернетку. "
    "Щоб заснути, скажи до побачення. Для виходу скажи заверши програму "
    "чи підсумуй \u0456 вийди."
)


def switch_profile(chat: ActiveChat, user_id: str, window: int) -> None:
    """Publish a switch only after the new profile and history are available."""
    target = find_profile(chat.store, user_id)
    if target is None:
        raise StorageError("That user is not available.")
    if user_id != chat.user_id:
        session = open_session(chat.store, user_id, target.display_name)
        history = chat.store.load_recent(user_id, session, window)
        chat.user_id, chat.display_name = user_id, target.display_name
        chat.session_id, chat.history = session, history


def _grounded(command: Command, request: str) -> bool:
    """Do not propose invented personal content or an implicit memory save."""
    if command.name == "exit_agent":
        return bool(
            re.search(
                r"\b(?:вийди|виходь|вимкнись|вимкнися|exit|quit|shut down|"
                r"(?:закрий|заверши|зупини|припини|close|terminate)\s+"
                r"(?:(?:цю|цей|the|this)\s+)?"
                r"(?:програму|застосунок|додаток|роботу|app|application|program))\b",
                normalize(request),
            )
        )
    writes = {"propose_memory_save", "propose_memory_update", "create_profile"}
    if command.name in writes and not re.search(
        rf"(?<!\w){re.escape(normalize(command.text))}(?!\w)", normalize(request)
    ):
        return False
    # A bare preference cannot be its own instruction to save it. Allow
    # paraphrases in any language without a trigger-word dictionary.
    if command.name == "propose_memory_save":
        return normalize(request) != normalize(command.text)
    return True


def _number(target: str) -> int | None:
    # Only a whole choice can identify an item. Never pick the first
    # number mentioned in a correction, denial or search query.
    target = re.sub(r"^(?:номер|number|the) ", "", target)
    target = re.sub(r" (?:розмови|розмову|факт|профіль|one)$", "", target)
    for index, names in enumerate(_NUMBERS, 1):
        if target == str(index) or target in names:
            return index
    return None


def prompt_reply(text: str) -> bool:
    """Recognize standalone decisions and choices after interrupted read-back."""
    phrase = normalize(text)
    return (
        phrase in APPROVALS
        or phrase in {"ні", "no", "скасуй", "cancel"}
        or _number(phrase) is not None
    )


@dataclass(frozen=True)
class Choice:
    key: str
    label: str


def _listing(items: list[Choice]) -> str:
    return ". ".join(f"{n}. {item.label}" for n, item in enumerate(items, 1))


class Cancelled(Exception):
    """No usable selection or confirmation was received."""


@dataclass
class Conversation:
    chat: ActiveChat
    limits: ModelLimits
    model: str
    ask: Callable[[str], str] = field(init=False, repr=False)
    last_reply: str = ""
    sleeping: bool = False
    done: bool = False
    choices: list[Choice] = field(default_factory=list)
    choice_context: tuple = ()
    expires: float = 0

    @property
    def owner(self) -> tuple[str, str]:
        return self.chat.user_id, self.chat.session_id

    def reset(self) -> None:
        self.last_reply = ""
        self.choices.clear()
        self.choice_context = ()

    def respond(self, text: str) -> str | None:
        """Resolve the current request once. Model text is never parsed as a tool."""
        if text.lstrip().startswith("/"):
            self.chat.report("Spoken slash commands are ignored.")
            return None
        self.limits.check_active()
        short_answer = normalize(text) in {"так", "ні", "yes", "no"}
        if short_answer and not self.last_reply.rstrip().endswith("?"):
            return None
        direct = not short_answer and direct_request(text)
        result = shortcut(text) if direct else None
        if result is None:
            result = complete_turn(self.model, text, self.limits, self.chat)
        self.limits.check_active()
        if isinstance(result, Command):
            if not direct or not _grounded(result, text):
                return None
            return self._dispatch(result)
        return result

    def _dispatch(self, cmd: Command) -> str | None:
        if profile_command(cmd) and not self.limits.voice_profiles:
            return "Голосове керування профілями вимкнено."
        actions = {
            "current_local_time": tools.spoken_ukrainian_time,
            "show_help": self._help,
            "replay_last_reply": lambda: self.last_reply or "Ще немає відповіді.",
            "stop_speech": lambda: None,
            "sleep": self._sleep,
            "exit_agent": self._exit,
            "summarize_and_exit": self._summarize,
            "list_memories": lambda: self._facts(""),
            "search_memories": lambda: self._facts(cmd.text),
            "propose_memory_save": lambda: self._save(cmd.text),
            "propose_memory_update": lambda: self._change(cmd, delete=False),
            "propose_memory_delete": lambda: self._change(cmd, delete=True),
            "list_sessions": self._sessions,
            "new_session": self._new,
            "resume_session": lambda: self._resume(cmd.target),
            "show_draft": lambda: self._draft(discard=False),
            "discard_draft": lambda: self._draft(discard=True),
            "list_profiles": self._profiles,
            "create_profile": lambda: self._create(cmd.text),
            "switch_profile": lambda: self._switch(cmd.target),
        }
        action = actions.get(cmd.name)
        try:
            return action() if action else None
        except Cancelled:
            return "Скасовано."
        except (StorageError, InvalidDisplayName, tools.ClockReadError) as exc:
            self.chat.report(str(exc))
            return "Помилка виконання команди."

    def _help(self) -> str:
        if self.limits.voice_profiles:
            return _HELP + " Можна показати, створити чи перемкнути профіль."
        return _HELP

    def _sleep(self) -> None:
        self.sleeping = True
        self.reset()

    def _exit(self) -> None:
        self.done = True
        self.reset()

    def _summarize(self) -> None:
        self._confirm("Підсумувати розмову та вийти? Це може бути платний запит.")
        final_summary(self.model, self.limits, self.chat)
        self._exit()

    def _answer(self, question: str) -> str:
        owner = self.owner
        answer = self.ask(question)
        self.limits.check_active()
        if owner != self.owner or answer.rstrip().endswith("?"):
            raise Cancelled
        return normalize(answer)

    def _confirm(self, question: str) -> None:
        # The proposal lives only on this stack, never in replay or SQLite.
        if self._answer(question) not in APPROVALS:
            raise Cancelled

    def _show(self, kind: str, items: list[Choice]) -> str:
        self.choices = items[:PAGE_SIZE]
        self.choice_context = (kind, *self.owner)
        self.expires = time.monotonic() + CHOICE_SECONDS
        return _listing(self.choices) or "Нічого не знайдено."

    def _pick(self, kind: str, target: str, items: list[Choice]) -> Choice:
        target = normalize(target)
        number = _number(target)
        if number:
            if (
                self.choice_context != (kind, *self.owner)
                or time.monotonic() >= self.expires
                or number > len(self.choices)
                or self.choices[number - 1] not in items
            ):
                raise Cancelled
            return self.choices[number - 1]
        if target:
            items = [item for item in items if target in normalize(item.label)]
        if not items:
            raise Cancelled
        if len(items) == 1 and target:
            return items[0]
        listing = self._show(kind, items)
        number = _number(self._answer(f"{listing}. Назви номер."))
        if not number or number > len(self.choices):
            raise Cancelled
        return self.choices[number - 1]

    def _records(self, query: str = "") -> list[Choice]:
        store, uid = self.chat.store, self.chat.user_id
        records = (
            search_memories(store, uid, query) if query else list_memories(store, uid)
        )
        return [Choice(row.memory_id, row.text) for row in records]

    def _facts(self, query: str) -> str:
        return self._show("memory", self._records(query))

    def _save(self, text: str) -> str:
        if not text:
            return "Що саме зберегти?"
        self._confirm(f"Зберегти факт «{text}»?")
        save_memory(self.chat.store, self.chat.user_id, self.chat.display_name, text)
        self.reset()
        return "Збережено."

    def _change(self, cmd: Command, *, delete: bool) -> str:
        record = self._pick("memory", cmd.target, self._records())
        store, uid = self.chat.store, self.chat.user_id
        if delete:
            self._confirm(f"Видалити факт «{record.label}»?")
            delete_memory(store, uid, record.key, expected=record.label)
        else:
            if not cmd.text:
                return "Який новий текст факту?"
            self._confirm(f"Замінити «{record.label}» на «{cmd.text}»?")
            update_memory(store, uid, record.key, cmd.text, expected=record.label)
        self.reset()
        return "Видалено." if delete else "Оновлено."

    def _conversations(self) -> list[Choice]:
        return [
            Choice(row.session_id, row.created_at)
            for row in list_sessions(self.chat.store, self.chat.user_id)
        ]

    def _sessions(self) -> str:
        return self._show("session", self._conversations())

    def _new(self) -> str:
        self._confirm("Почати нову розмову?")
        chat = self.chat
        chat.session_id = create_session(chat.store, chat.user_id, chat.display_name)
        chat.history = []
        self.reset()
        return "Починаємо нову розмову."

    def _resume(self, target: str) -> str:
        chat = self.chat
        items = self._conversations()
        if normalize(target).startswith(("попередн", "previous")):
            other = [item for item in items if item.key != chat.session_id]
            if not other:
                return "Інших розмов немає."
            item = other[0]
        else:
            item = self._pick("session", target, items)
        if chat.session_id == item.key:
            return "Ця розмова вже активна."
        self._confirm(f"Відкрити розмову від {item.label}?")
        chat.history = resume_session(
            chat.store, chat.user_id, item.key, self.limits.max_history_turns
        )
        chat.session_id = item.key
        self.reset()
        return "Розмову відновлено."

    def _draft(self, *, discard: bool) -> str:
        store = self.chat.store
        draft = store.load_draft(*self.owner)
        if not draft:
            return "Чернетки немає."
        if not discard:
            return draft
        self._confirm(f"Видалити чернетку «{draft}»?")
        if not store.delete_draft(*self.owner, expected=draft):
            raise Cancelled
        self.reset()
        return "Чернетку видалено."

    def _people(self) -> list[Choice]:
        return [
            Choice(row.user_id, row.display_name)
            for row in list_profiles(self.chat.store)
        ]

    def _profiles(self) -> str:
        return self._show("profile", self._people())

    def _create(self, name: str) -> str:
        if not name:
            return "Яке ім'я використати?"
        self._confirm(f"Створити профіль «{name}»?")
        create_profile(self.chat.store, name)
        self.reset()
        return "Профіль створено."

    def _switch(self, target: str) -> str:
        profile = self._pick("profile", target, self._people())
        self._confirm(f"Перейти до профілю «{profile.label}»?")
        switch_profile(self.chat, profile.key, self.limits.max_history_turns)
        self.reset()
        return "Профіль змінено."
