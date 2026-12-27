"""Resolve local choices and run one voice action against the current chat."""
# Ukrainian phrases and patterns are intentional.
# ruff: noqa: RUF001

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from robot_agent import spoken, tools
from robot_agent.agent import ModelLimits
from robot_agent.chat import (
    ActiveChat,
    Problem,
    cancel_summary,
    complete_turn,
    final_summary,
    standby_summary,
)
from robot_agent.context import matching_facts
from robot_agent.identity import (
    InvalidDisplayName,
    create_profile,
    find_profile,
    list_profiles,
)
from robot_agent.interrupt import Interrupted
from robot_agent.memory import (
    MEMORY_UNAVAILABLE,
    MemoryRecord,
    delete_memory,
    list_memories,
    save_memory,
    update_memory,
)
from robot_agent.neck import UNAVAILABLE as NECK_UNAVAILABLE
from robot_agent.neck import Neck
from robot_agent.objects import Observation
from robot_agent.objects_runtime import UNAVAILABLE
from robot_agent.sessions import (
    create_session,
    list_sessions,
    open_session,
    resume_session,
)
from robot_agent.storage import StorageError
from robot_agent.voice_tools import (
    Command,
    ObjectQuestion,
    allow_visual_proposal,
    direct_request,
    discuss_held_item,
    enrollment_request,
    hand_request,
    named_object_fact,
    neck_action,
    normalize,
    object_question,
    profile_command,
    refers_to_object,
    shortcut,
    showing_now,
)

CHOICE_SECONDS = 60
OBJECT_SECONDS = 15
CONFIRM_SECONDS = 10
PAGE_SIZE = 5
WAIT_SECONDS = 4
MAX_CORRECTIONS = 3
MAX_ATTEMPTS = 3
_NEGATION = re.compile(r"\b(?:не|ні|not|no)\b")
_NUMBERS = (
    ("один", "перший", "першу", "першої", "one", "first"),
    ("два", "другий", "другу", "другої", "two", "second"),
    ("три", "третій", "третю", "третьої", "three", "third"),
    ("чотири", "четвертий", "четверту", "four", "fourth"),
    ("п'ять", "п'ятий", "п'яту", "five", "fifth"),
)
_PROFILE_HELP = " Можна показати, створити чи перемкнути профіль."
_READ_ONLY = frozenset(
    {
        "current_local_time",
        "show_help",
        "replay_last_reply",
        "stop_speech",
        "list_memories",
        "search_memories",
        "list_sessions",
        "show_draft",
        "list_profiles",
    }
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
        chat.reset_summary_state()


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
    if command.name.startswith("propose_memory_") and enrollment_request(request):
        return False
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
        spoken.approves(phrase)
        or phrase in {"ні", "no", "скасуй", "cancel"}
        or _number(phrase) is not None
    )


@dataclass(frozen=True)
class Choice:
    key: str
    label: str


def _listing(items: list[Choice]) -> str:
    return ". ".join(f"{n}. {item.label}" for n, item in enumerate(items, 1))


def _matches(
    target: str, items: list[Choice], *, whole_words: bool = False
) -> list[Choice]:
    """Prefer the exact text. Only search and confirmed choices may use word stems."""
    phrase = normalize(target)
    exact = [item for item in items if normalize(item.label) == phrase]
    if exact or not phrase:
        return exact
    if whole_words:
        # A stem match for «чай» could otherwise delete a fact about «чайник».
        words = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
        return [item for item in items if words.search(normalize(item.label))]
    literal = re.compile(rf"(?<!\w){re.escape(phrase)}")
    records = [MemoryRecord(item.key, item.label, "", "") for item in items]
    found = {record.memory_id for record in matching_facts(target, records)}
    return [
        item
        for item in items
        if item.key in found or literal.search(normalize(item.label))
    ]


def _once_after(seconds: float, action: Callable[[], None]) -> Callable[[], None]:
    """Return a callback to poll. It runs action once, after the delay."""
    due = time.monotonic() + seconds
    done = False

    def poll() -> None:
        nonlocal done
        if not done and time.monotonic() >= due:
            done = True
            action()

    return poll


class Cancelled(Exception):
    """No usable selection or confirmation. The text says so to the person."""


@dataclass(frozen=True)
class RecentObject:
    owner: tuple[str, str]
    held: bool
    expires: float
    label: str | None

    def available(self) -> bool:
        return bool(self.label) and time.monotonic() < self.expires


@dataclass
class Conversation:
    chat: ActiveChat
    limits: ModelLimits
    model: str
    ask: Callable[[str], str] = field(init=False, repr=False)
    cue: Callable[[], None] | None = field(default=None, repr=False)
    verbs: str = ""
    last_reply: str = ""
    sleeping: bool = False
    done: bool = False
    choices: list[Choice] = field(default_factory=list)
    choice_context: tuple = ()
    expires: float = 0
    registered: bool = False
    neck: Neck | None = field(default=None, repr=False)
    enroll_voice: Callable[[], str] | None = field(default=None, repr=False)
    offer_voice_enrollment: bool = False
    enrollment_reply: bool = field(default=False, init=False)
    look: Callable[[bool], Observation] | None = field(default=None, repr=False)
    object_followup: RecentObject | None = field(default=None, repr=False)
    confirmations: bool = True

    @property
    def owner(self) -> tuple[str, str]:
        return self.chat.user_id, self.chat.session_id

    def reset(self) -> None:
        self.last_reply = ""
        self.object_followup = None
        self.choices.clear()
        self.choice_context = ()

    def respond(self, text: str) -> str | None:
        """Resolve the current request once. Model text is never parsed as a tool."""
        self.enrollment_reply = False
        previous, self.object_followup = self.object_followup, None
        if text.lstrip().startswith("/"):
            self.chat.report("Spoken slash commands are ignored.")
            return None
        self.limits.check_active()
        short_answer = normalize(text) in {"так", "ні", "yes", "no"}
        if short_answer and not self.last_reply.rstrip().endswith("?"):
            return None
        direct = not short_answer and direct_request(text)
        if direct and (result := shortcut(text)):
            return self._shortcut(result, text)
        if self.registered or self.look:
            return self._registered_turn(text, previous)
        return self._finish(self._converse(text), text)

    def _shortcut(self, result: Command, text: str) -> str | None:
        if self.neck and result.name == "stop_speech":
            self.neck.stop()
        if result.name == "request_voice_enrollment":
            return self._enroll()
        return self._finish(result, text, explicit=True)

    def _enroll(self) -> str:
        self.reset()
        self.enrollment_reply = True
        if not self.registered or self.enroll_voice is None:
            return "Для реєстрації голосу потрібен режим робота й перевірка обличчя."
        return self.enroll_voice()

    def _registered_turn(self, text: str, previous: RecentObject | None) -> str | None:
        if self.registered and (action := neck_action(text)):
            return self.neck.command(action) if self.neck else NECK_UNAVAILABLE
        if discuss_held_item(text):
            answer = self._observe(True)
            fresh = self.object_followup
            if fresh and fresh.available() and not self.chat.missing_config:
                return self._discuss(text, fresh)
            return answer
        return self._visual_turn(text, previous)

    def _visual_turn(self, text: str, previous: RecentObject | None) -> str | None:
        if previous and (previous.owner != self.owner or not self.look):
            previous = None
        if normalize(text) in {"що ти щойно бачив", "що ти щойно побачив"}:
            return self._recap(previous)
        allowed = allow_visual_proposal(text)
        question = object_question(text) if allowed else None
        if question and (previous or question.held is not None):
            return self._object_answer(text, question, previous)
        offline = self.look is None or bool(self.chat.missing_config)
        if allowed and offline and showing_now(text):
            return self._observe(hand_request(text))
        if previous and previous.available():
            if fact := named_object_fact(text):
                return self._dispatch(fact)
            if refers_to_object(text) and not showing_now(text):
                return self._discuss(text, previous)
        offer = self.look is not None and allowed and question is None
        return self._choose_tool(text, offer)

    def _recap(self, previous: RecentObject | None) -> str:
        if previous and previous.available():
            self.object_followup = previous
            return f"Мені здалося, що це {previous.label}."
        return "Не маю свіжого спостереження. Покажи предмет ще раз."

    def _choose_tool(self, text: str, offer: bool) -> str | None:
        owner = self.owner
        enroll = (
            self.registered
            and self.offer_voice_enrollment
            and self.enroll_voice is not None
        )
        result = self._converse(
            text, offer_objects=offer, offer_voice_enrollment=enroll
        )
        if owner != self.owner:
            raise Interrupted
        if enroll and result == Command("request_voice_enrollment"):
            if enrollment_request(text):
                return self._enroll()
            return spoken.UNCLEAR_REQUEST
        if result != Command("identify_object") or not offer:
            return self._finish(result, text)
        if not showing_now(text):
            # A novel invitation can still work without a phrase dictionary.
            # A model guess alone must not initiate a camera burst.
            if not self.confirmations:
                return spoken.UNCLEAR_REQUEST
            try:
                self._confirm("Подивитися на предмет зараз?", "подивись|поглянь|look")
            except Cancelled:
                return "Гаразд, не дивлюся."
        return self._observe(hand_request(text))

    def _discuss(self, text: str, previous: RecentObject) -> str | None:
        """Use an existing sighting without asking the camera for another one."""
        result = self._converse(text, recent_object=previous.label)
        if isinstance(result, str) and not self.chat.problem:
            # A plain reply can repeat the label. Keep it out of replay.
            self.object_followup = previous
        return self._finish(result, text)

    def _object_answer(
        self, text: str, question: ObjectQuestion, previous: RecentObject | None
    ) -> str:
        self.reset()
        if self.look is None:
            return UNAVAILABLE
        held = question.held
        if held is None:
            if previous is None or time.monotonic() >= previous.expires:
                return "Уточни, що показуєш. Предмет у руці чи в центрі кадру?"
            held = previous.held
        if question.paraphrase and not self.chat.missing_config:
            result = self._converse(text, object_question=True)
            if result != Command("identify_object"):
                return result if isinstance(result, str) else spoken.UNCLEAR_REQUEST
        return self._observe(held)

    def _observe(self, held: bool) -> str:
        self.reset()
        if self.look is None:
            return UNAVAILABLE
        self.limits.check_active()
        result = self.look(held)
        self.limits.check_active()
        self.object_followup = RecentObject(
            self.owner, held, time.monotonic() + OBJECT_SECONDS, result.label
        )
        return result.reply

    def _finish(
        self, result: str | Command, text: str, *, explicit: bool = False
    ) -> str | None:
        if not isinstance(result, Command):
            return result
        if result.name in {
            "identify_object",
            "clarify_object",
            "request_voice_enrollment",
        }:
            return spoken.UNCLEAR_REQUEST
        if not direct_request(text) or not _grounded(result, text):
            return spoken.UNCLEAR_REQUEST
        # A model proposal (including a replayed draft) cannot authorize a write.
        if (
            not self.confirmations
            and result.name not in _READ_ONLY
            and (not explicit or "?" in text)
        ):
            return spoken.UNCLEAR_REQUEST
        return self._dispatch(result)

    def _converse(
        self,
        text: str,
        *,
        object_question: bool = False,
        offer_objects: bool = False,
        offer_voice_enrollment: bool = False,
        recent_object: str | None = None,
    ) -> str | Command:
        """Return the model's reply or action, or a spoken reason for having none."""
        limits = replace(
            self.limits,
            object_question=object_question,
            offer_objects=offer_objects,
            offer_voice_enrollment=offer_voice_enrollment,
            recent_object=recent_object,
        )
        if self.cue:
            limits = replace(limits, on_wait=_once_after(WAIT_SECONDS, self.cue))
        try:
            result = complete_turn(self.model, text, limits, self.chat)
        except StorageError as exc:
            self.chat.report(str(exc))
            self.chat.problem = Problem.REQUEST
            return spoken.TURN_NOT_SAVED
        self.limits.check_active()
        return spoken.spoken_problem(self.chat) if result is None else result

    def _dispatch(self, cmd: Command) -> str | None:
        if profile_command(cmd) and not self.limits.voice_profiles:
            return "Голосове керування профілями вимкнено."
        actions = {
            "current_local_time": tools.spoken_ukrainian_time,
            "show_help": self._help,
            "replay_last_reply": lambda: self.last_reply or "Ще немає відповіді.",
            "stop_speech": lambda: None,
            "sleep": self.standby,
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
            "retry_draft": self._retry,
            "list_profiles": self._profiles,
            "create_profile": lambda: self._create(cmd.text),
            "switch_profile": lambda: self._switch(cmd.target),
        }
        action = actions.get(cmd.name)
        try:
            return action() if action else None
        except Cancelled as exc:
            return str(exc)
        except InvalidDisplayName as exc:
            self.chat.report(str(exc))
            return "Таке ім'я не підходить. Скажи інше."
        except tools.ClockReadError as exc:
            self.chat.report(str(exc))
            return "Не вдалося дізнатися час. Спробуй ще раз."
        except StorageError as exc:
            self.chat.report(str(exc))
            changed = exc.args == (MEMORY_UNAVAILABLE,)
            return spoken.FACT_CHANGED if changed else spoken.STORAGE_FAILED

    def _help(self) -> str:
        return spoken.HELP + (_PROFILE_HELP if self.limits.voice_profiles else "")

    def standby(self) -> None:
        self.sleeping = True
        self.reset()
        if self.neck and self.chat.summary_on_standby and self.chat.summary_dirty:
            self.neck.stop()
        standby_summary(self.model, self.limits, self.chat)

    def _exit(self) -> None:
        self.done = True
        self.reset()

    def _summarize(self) -> str | None:
        self._confirm_change(
            "Підсумувати розмову та вийти? Це може бути платний запит.",
            spoken.SUMMARIZE,
        )
        if self.neck:
            self.neck.stop()
        outcome = final_summary(self.model, self.limits, self.chat)
        self._exit()
        return spoken.SUMMARY_RESULTS[outcome]

    def approves(self, answer: str) -> bool:
        return spoken.approves(answer, self.verbs)

    def _answer(self, question: str, verbs: str = "") -> str:
        """Ask and return the raw answer. verbs also approve the current proposal."""
        owner, self.verbs = self.owner, verbs
        answer = self.ask(question).strip()
        self.limits.check_active()
        if owner != self.owner or answer.endswith("?"):
            raise Cancelled(spoken.unchanged("?"))
        return answer

    def _confirm(self, question: str, verbs: str) -> None:
        # The proposal lives only on this stack, never in replay or SQLite.
        answer = self._answer(question, verbs)
        if not self.approves(answer):
            raise Cancelled(spoken.unchanged(answer))

    def _confirm_change(self, question: str, verbs: str) -> None:
        if self.confirmations:
            self._confirm(question, verbs)
        else:
            self.limits.check_active()

    def _attempt(self, action: Callable[[], object], failed: str) -> None:
        """Run a change. After a storage failure only the person can repeat it."""
        for remaining in reversed(range(MAX_ATTEMPTS)):
            try:
                action()
                return
            except StorageError as exc:
                if exc.args == (MEMORY_UNAVAILABLE,):
                    raise
                self.chat.report(str(exc))
                if not self.confirmations:
                    break
            if remaining:
                self._confirm(f"{failed} Спробувати ще раз?", spoken.RETRY)
        raise Cancelled(f"{failed} Спробуй пізніше.")

    def _show(self, kind: str, items: list[Choice]) -> str:
        self.choices = items[:PAGE_SIZE]
        self.choice_context = (kind, *self.owner)
        self.expires = time.monotonic() + CHOICE_SECONDS
        more = len(items) - len(self.choices)
        hint = f". І ще {more}. Щоб почути інші, назви тему" if more else ""
        return _listing(self.choices) + hint

    def _pick(self, kind: str, target: str, items: list[Choice]) -> Choice:
        number = _number(normalize(target))
        if number:
            if (
                self.choice_context != (kind, *self.owner)
                or time.monotonic() >= self.expires
                or number > len(self.choices)
                or self.choices[number - 1] not in items
            ):
                raise Cancelled(spoken.STALE_LIST)
            return self.choices[number - 1]
        if target:
            items = _matches(target, items, whole_words=not self.confirmations)
        if not items:
            raise Cancelled(spoken.MISSING[kind])
        if len(items) == 1 and target:
            return items[0]
        return self._choose(kind, items)

    def _choose(self, kind: str, items: list[Choice]) -> Choice:
        listing = self._show(kind, items)
        answer = self._answer(f"Є кілька варіантів. {listing}. Назви номер.")
        number = _number(normalize(answer))
        if number and number <= len(self.choices):
            return self.choices[number - 1]
        # A name can narrow the choice too, but never one the person excluded.
        named = (
            []
            if _NEGATION.search(normalize(answer))
            else _matches(answer, items, whole_words=not self.confirmations)
        )
        if len(named) != 1:
            raise Cancelled(
                spoken.unchanged(answer)
                if not answer or spoken.refuses(answer)
                else "Не зрозумів, який варіант обрати, тому нічого не змінив."
            )
        return named[0]

    def _records(self) -> list[Choice]:
        """Return the current user's facts. Exact duplicates are one choice."""
        unique: dict[str, Choice] = {}
        for row in list_memories(self.chat.store, self.chat.user_id):
            unique.setdefault(normalize(row.text), Choice(row.memory_id, row.text))
        return list(unique.values())

    def _facts(self, query: str) -> str:
        records = self._records()
        found = _matches(query, records) if query else records
        if not found:
            return spoken.NO_MATCHING_FACTS if query else spoken.NO_FACTS
        return self._show("memory", found)

    def _save(self, text: str) -> str:
        for _ in range(MAX_CORRECTIONS):
            if spoken.vague(text):
                return spoken.WHICH_FACT
            if any(
                normalize(item.label) == normalize(text) for item in self._records()
            ):
                return f"Я вже це пам'ятаю: «{text}»."
            if not self.confirmations:
                self.limits.check_active()
                break
            answer = self._answer(f"Зберегти факт «{text}»?", spoken.SAVE)
            if self.approves(answer):
                break
            text = self._correction(text, answer)
        else:
            raise Cancelled("Не вдалося узгодити факт, тому нічого не зберіг.")
        chat = self.chat
        self._attempt(
            lambda: save_memory(chat.store, chat.user_id, chat.display_name, text),
            "Не вдалося зберегти.",
        )
        self.reset()
        return f"Зберіг: «{text}»."

    def _correction(self, text: str, answer: str) -> str:
        fixed = spoken.corrected(text, answer)
        if fixed == "":
            fixed = answer = self._answer(spoken.WHOLE_FACT).strip(" .!,…")
            if spoken.approves(answer) or spoken.refuses(answer):
                fixed = None
        if not fixed:
            raise Cancelled(spoken.unchanged(answer))
        return fixed

    def _change(self, cmd: Command, *, delete: bool) -> str:
        records, target = self._records(), cmd.target
        if not self.confirmations and (
            spoken.vague(target)
            or normalize(target) in {"все", "усе", "all", "everything"}
            or (not delete and spoken.vague(cmd.text))
        ):
            return spoken.WHICH_FACT
        # Whisper often joins the preposition: «забудь прочай».
        joined = re.fullmatch(r"про(\w{3,})", normalize(target))
        if self.confirmations and joined and not _matches(target, records):
            target = joined[1]
        record = self._pick("memory", target, records)
        store, uid = self.chat.store, self.chat.user_id
        if delete:
            self._confirm_change(f"Видалити факт «{record.label}»?", spoken.DELETE)
            self._attempt(lambda: self._erase(record), "Не вдалося видалити.")
        else:
            if not cmd.text:
                return "Який новий текст факту?"
            self._confirm_change(
                f"Замінити «{record.label}» на «{cmd.text}»?", spoken.UPDATE
            )
            self._attempt(
                lambda: update_memory(
                    store, uid, record.key, cmd.text, expected=record.label
                ),
                "Не вдалося змінити.",
            )
        self.reset()
        return "Готово, цей факт видалено." if delete else f"Оновив: «{cmd.text}»."

    def _erase(self, record: Choice) -> None:
        """Delete the fact and its exact duplicates. The chosen row goes last."""
        store, uid = self.chat.store, self.chat.user_id
        for row in list_memories(store, uid):
            same = normalize(row.text) == normalize(record.label)
            if same and row.memory_id != record.key:
                delete_memory(store, uid, row.memory_id, expected=row.text)
        delete_memory(store, uid, record.key, expected=record.label)

    def _conversations(self) -> list[Choice]:
        return [
            Choice(row.session_id, row.created_at)
            for row in list_sessions(self.chat.store, self.chat.user_id)
        ]

    def _sessions(self) -> str:
        return self._show("session", self._conversations())

    def _new(self) -> str:
        self._confirm_change("Почати нову розмову?", spoken.START)
        chat = self.chat
        cancel_summary(chat)
        chat.session_id = create_session(chat.store, chat.user_id, chat.display_name)
        chat.reset_summary_state()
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
        self._confirm_change(f"Відкрити розмову від {item.label}?", spoken.OPEN)
        cancel_summary(chat)
        chat.history = resume_session(
            chat.store, chat.user_id, item.key, self.limits.max_history_turns
        )
        chat.session_id = item.key
        chat.reset_summary_state()
        self.reset()
        return "Розмову відновлено."

    def _draft(self, *, discard: bool) -> str:
        store = self.chat.store
        draft = store.load_draft(*self.owner)
        if not draft:
            return spoken.NO_DRAFT
        if not discard:
            return (
                f"Чернетка: «{draft}». Скажи «спробуй ще раз», щоб надіслати її, "
                "або «видали чернетку»."
            )
        self._confirm_change(f"Видалити чернетку «{draft}»?", spoken.DELETE)
        removed = []
        self._attempt(
            lambda: removed.append(store.delete_draft(*self.owner, expected=draft)),
            "Не вдалося видалити чернетку.",
        )
        if not removed[-1]:
            raise Cancelled("Чернетка вже змінилася, тому я її не видаляв.")
        self.reset()
        return "Чернетку видалено."

    def _retry(self) -> str | None:
        """Send the draft as if it were said again. Keep it until that succeeds."""
        draft = self.chat.store.load_draft(*self.owner)
        if not draft:
            return f"{spoken.NO_DRAFT} Повтори, будь ласка, свій запит."
        if enrollment_request(draft):
            return "Для реєстрації голосу попроси мене про це ще раз."
        if self.registered and (
            object_question(draft) or showing_now(draft) or discuss_held_item(draft)
        ):
            return "Покажи предмет і запитай ще раз, будь ласка."
        result = self._converse(draft)
        self.limits.check_active()
        if self.chat.problem is None:
            try:
                self.chat.store.delete_draft(*self.owner, expected=draft)
            except StorageError as exc:
                # The reply is already paid for and saved. Speak it anyway.
                self.chat.report(str(exc))
        return self._finish(result, draft)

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
        self._confirm(f"Створити профіль «{name}»?", spoken.CREATE)
        create_profile(self.chat.store, name)
        self.reset()
        return "Профіль створено."

    def _switch(self, target: str) -> str:
        profile = self._pick("profile", target, self._people())
        self._confirm(f"Перейти до профілю «{profile.label}»?", spoken.SWITCH)
        switch_profile(self.chat, profile.key, self.limits.max_history_turns)
        self.reset()
        return "Профіль змінено."
