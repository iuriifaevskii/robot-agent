"""What the person hears: memory, drafts, waiting, errors and standby."""
# ruff: noqa: F811, RUF001

import asyncio
import sys
from dataclasses import replace
from unittest.mock import Mock

import pytest
from pydantic_ai import AgentRunError, UsageLimitExceeded, models
from pydantic_ai.messages import ModelResponse, TextPart

from robot_agent import agent, cli, commands, spoken, tools
from robot_agent.context import select_fact_texts
from robot_agent.memory import list_memories, save_memory
from robot_agent.storage import ConversationStore, StorageError
from robot_agent.usage import DailyBudget, SessionBudget
from robot_agent.voice import SpeechTooLong, TranscriptionError
from robot_agent.voice_loop import COMMAND_PROMPT, DEFAULT_WAKE, VoiceLoop
from tests.test_cli import _configure
from tests.test_room_voice import RoomSim, build, reply
from tests.test_tools import _LocalFunctionModel
from tests.test_voice_commands import Room, dialog, facts  # noqa: F401

TEA = "я люблю зелений чай"


class Speech(Room):
    """A room where a listen can also fail."""

    def listen(self, timeout, prompt=""):
        item = super().listen(timeout, prompt)
        if isinstance(item, Exception):
            raise item
        return item


def talk(dialog, *speech, **options):
    room = Speech([*speech, "Робот, заверши програму"], **options)
    dialog.limits = replace(dialog.limits, cancelled=lambda: False)
    VoiceLoop(room, dialog, Mock()).hands_free(DEFAULT_WAKE, 10)
    return room.spoken


def ready(dialog, monkeypatch, respond):
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    _configure(monkeypatch)
    dialog.chat.missing_config = ()
    model, real = _LocalFunctionModel(respond), agent.Agent
    monkeypatch.setattr(agent, "Agent", lambda _name, **kw: real(model, **kw))


def answer(text):
    return lambda _messages, _info: ModelResponse(parts=[TextPart(text)])


@pytest.mark.parametrize(
    "yes", ["Так, збережи.", "Так. Будь ласка!", "Ага", "Збережи це", "Yes, please"]
)
def test_natural_approval_saves_and_survives_restart(dialog, yes):
    heard = talk(dialog, f"Робот, запам'ятай, що {TEA}", yes)
    assert heard == [f"Зберегти факт «{TEA}»?", f"Зберіг: «{TEA}»."]

    reopened = cli._open_chat(cli.resolve_user(), 6)
    for other in ("люблю каву", "люблю піцу", "люблю джаз"):
        save_memory(reopened.store, reopened.user_id, "Test", other)
    records = list_memories(reopened.store, reopened.user_id)
    assert select_fact_texts("Який чай я люблю?", records, 3) == [TEA]


@pytest.mark.parametrize(
    ("no", "reason"),
    [
        ("Ні, дякую", "Добре"),
        ("Ні, не треба", "Добре"),
        ("", "Не почув відповіді"),
        ("Мабуть", "Не почув чіткого"),
        ("Так, видали", "Не почув чіткого"),
        (SpeechTooLong("long"), "Не почув відповіді"),
    ],
)
def test_anything_but_a_clear_yes_changes_nothing(dialog, no, reason):
    heard = talk(dialog, f"Робот, запам'ятай, що {TEA}", no)
    assert heard[1].startswith(reason)
    assert facts(dialog) == []


@pytest.mark.parametrize(
    ("correction", "expected"),
    [
        ("Ні, чорний чай", "я люблю чорний чай"),
        ("Ні, я люблю какао", "я люблю какао"),
        ("Ні, запам'ятай, що я люблю какао", "я люблю какао"),
    ],
)
def test_a_correction_is_read_back_before_saving(
    dialog,
    correction,
    expected,
):
    heard = talk(dialog, f"Робот, запам'ятай, що {TEA}", correction, "так")
    assert heard[1:] == [f"Зберегти факт «{expected}»?", f"Зберіг: «{expected}»."]
    assert facts(dialog) == [expected]


def test_an_unclear_correction_asks_for_the_whole_fact(dialog):
    request = f"Робот, запам'ятай, що {TEA}"
    heard = talk(dialog, request, "Ні, каву", "Я люблю каву.", "так")
    assert heard[1:3] == [spoken.WHOLE_FACT, "Зберегти факт «Я люблю каву»?"]
    assert facts(dialog) == ["Я люблю каву"]
    dialog.done = False
    assert talk(dialog, request, "Ні, сік", "ні")[-1] == "Добре, нічого не змінюю."
    assert facts(dialog) == ["Я люблю каву"]


def test_a_known_fact_is_not_saved_twice(dialog):
    dialog.respond(f"Запам'ятай, що {TEA}")
    dialog.ask.reset_mock()
    assert dialog.respond(f"Запам'ятай, що {TEA}!") == f"Я вже це пам'ятаю: «{TEA}»."
    dialog.ask.assert_not_called()
    assert facts(dialog) == [TEA]


def test_a_failed_save_is_repeated_only_after_approval(
    dialog,
    monkeypatch,
):
    save = ConversationStore.save_memory
    outcomes = [StorageError("disk"), None]

    def flaky(*args):
        if error := outcomes.pop(0):
            raise error
        return save(*args)

    monkeypatch.setattr(ConversationStore, "save_memory", flaky)
    heard = talk(dialog, f"Робот, запам'ятай, що {TEA}", "так", "Спробуй ще раз")
    assert heard[1:] == [
        "Не вдалося зберегти. Спробувати ще раз?",
        f"Зберіг: «{TEA}».",
    ]
    assert facts(dialog) == [TEA]


@pytest.mark.parametrize("which", ["другий", "зелений"])
def test_an_ambiguous_forget_asks_which_fact(dialog, which):
    store, uid = dialog.chat.store, dialog.chat.user_id
    for text in (TEA, TEA, "не п'ю чай увечері"):
        save_memory(store, uid, "Test", text)
    heard = talk(dialog, "Робот, забудь про чай", which, "так", "Що ти пам'ятаєш?")
    assert "1. не п'ю чай увечері. 2. " + TEA in heard[0]
    assert heard[1:] == [
        f"Видалити факт «{TEA}»?",
        "Готово, цей факт видалено.",
        "1. не п'ю чай увечері",
    ]
    # The exact duplicate is gone as well.
    assert facts(dialog) == ["не п'ю чай увечері"]


@pytest.mark.parametrize(
    "request_text",
    [
        "Забудь, що я люблю зелений чай",
        "Forget that я люблю зелений чай",
        "Забудь про чаї",
        "Видали факт про зеленого чаю",
    ],
)
def test_forget_finds_exact_and_inflected_facts(dialog, request_text):
    save_memory(dialog.chat.store, dialog.chat.user_id, "Test", TEA)
    save_memory(dialog.chat.store, dialog.chat.user_id, "Test", "маю кота")
    assert dialog.respond(request_text) == "Готово, цей факт видалено."
    assert facts(dialog) == ["маю кота"]
    assert dialog.respond("Що ти пам'ятаєш про чай?") == spoken.NO_MATCHING_FACTS


def test_forget_offers_every_word_form_but_no_partial_word(dialog):
    for text in ("люблю каву", "кава без цукру", "звичайний ранок"):
        save_memory(dialog.chat.store, dialog.chat.user_id, "Test", text)
    dialog.ask.return_value = "ні"
    assert dialog.respond("Забудь про каву") == "Добре, нічого не змінюю."
    question = dialog.ask.call_args.args[0]
    assert "люблю каву" in question and "кава без цукру" in question
    assert dialog.respond("Забудь про чай") == spoken.MISSING["memory"]


def test_forget_understands_a_joined_preposition(dialog):
    save_memory(dialog.chat.store, dialog.chat.user_id, "Test", TEA)
    dialog.ask.return_value = "ні"
    dialog.respond("Забудь прочай!")
    dialog.ask.assert_called_once_with(f"Видалити факт «{TEA}»?")
    assert dialog.respond("Забудь прокаву") == spoken.MISSING["memory"]


def test_missing_and_empty_memory_are_said_plainly(dialog):
    assert dialog.respond("What do you remember?") == spoken.NO_FACTS
    assert dialog.respond("Забудь про каву") == spoken.MISSING["memory"]
    dialog.ask.assert_not_called()
    for number in range(7):
        save_memory(dialog.chat.store, dialog.chat.user_id, "Test", f"страва {number}")
    assert "І ще 2" in dialog.respond("Що ти памятаєш?")


def test_failed_request_names_the_draft_and_it_can_be_resent(
    dialog,
    monkeypatch,
):
    outcomes = [AgentRunError("down"), AgentRunError("down"), "Марс червоний."]
    seen = []

    def respond(messages, _info):
        seen.append(messages[-1].parts[-1].content)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return ModelResponse(parts=[TextPart(outcome)])

    ready(dialog, monkeypatch, respond)
    dialog.chat.save_failed_input = True
    heard = talk(
        dialog,
        "Робот, розкажи про Марс",
        "прочитай чернетку",
        "спробуй ще раз",
        "спробуй ще раз",
        "спробуй ще раз",
        "видали чернетку",
        "прочитай чернетку",
    )
    failure = (
        "Не вдалося отримати відповідь. Твої слова я зберіг. "
        "Скажи «спробуй ще раз», «прочитай чернетку» або «видали чернетку»."
    )
    assert heard[0] == heard[2] == failure
    assert "«розкажи про Марс»" in heard[1]
    assert heard[3] == "Марс червоний."
    assert heard[4].startswith(spoken.NO_DRAFT)
    assert heard[5:] == [spoken.NO_DRAFT, spoken.NO_DRAFT]
    assert seen == ["розкажи про Марс"] * 3


def test_a_resent_draft_is_answered_when_its_removal_fails(dialog, monkeypatch):
    ready(dialog, monkeypatch, answer("Марс червоний."))
    dialog.chat.store.save_draft(*dialog.owner, "розкажи про Марс")
    monkeypatch.setattr(
        ConversationStore, "delete_draft", Mock(side_effect=StorageError("disk"))
    )
    assert dialog.respond("спробуй ще раз") == "Марс червоний."


def test_only_ordinary_listening_is_biased_toward_commands(dialog):
    prompts = []

    class Recorder(Speech):
        def listen(self, timeout, prompt=""):
            prompts.append(prompt)
            return super().listen(timeout, prompt)

    room = Recorder(["Робот", f"запам'ятай, що {TEA}", "ні", "заверши програму"])
    dialog.limits = replace(dialog.limits, cancelled=lambda: False)
    VoiceLoop(room, dialog, Mock()).hands_free(DEFAULT_WAKE, 10)
    assert prompts[1:] == [COMMAND_PROMPT, "", COMMAND_PROMPT]
    assert prompts[0] not in ("", COMMAND_PROMPT)


def test_failure_without_a_draft_does_not_claim_one(dialog, monkeypatch):
    def respond(_messages, _info):
        raise AgentRunError("secret provider detail")

    ready(dialog, monkeypatch, respond)
    reply_text = dialog.respond("Розкажи про Марс")
    assert reply_text == "Не вдалося отримати відповідь. Спробуй сказати ще раз."
    dialog.chat.save_failed_input = True
    monkeypatch.setattr(
        ConversationStore, "save_draft", Mock(side_effect=StorageError("disk"))
    )
    assert dialog.respond("Розкажи про Марс") == reply_text


def test_other_failures_have_their_own_next_step(dialog, monkeypatch):
    limit = "Exceeded the per_request_input_tokens_limit of 1"

    def respond(_messages, _info):
        raise UsageLimitExceeded(limit)

    ready(dialog, monkeypatch, respond)
    assert "Скажи коротше" in dialog.respond("Довге питання")
    dialog.chat.session_budget = SessionBudget(max_requests=1)
    dialog.chat.store.add_session_usage(*dialog.owner, 1, 0, 0)
    assert "«почни нову розмову»" in dialog.respond("Питання")
    dialog.chat.budget = DailyBudget(max_requests=1)
    today = tools.read_local_clock().date().isoformat()
    dialog.chat.store.add_daily_usage(today, 1, 0, 0)
    assert "на сьогодні" in dialog.respond("Питання")
    dialog.chat.missing_config = ("OPENAI_MODEL",)
    assert "не налаштовано" in dialog.respond("Питання")


def test_an_unsaved_turn_does_not_end_the_voice_session(
    dialog,
    monkeypatch,
):
    ready(dialog, monkeypatch, answer("Привіт"))
    monkeypatch.setattr(
        ConversationStore, "append_turn", Mock(side_effect=StorageError("disk"))
    )
    assert talk(dialog, "Робот, привіт") == [spoken.TURN_NOT_SAVED]


@pytest.mark.parametrize(("seconds", "cues"), [(0.3, [spoken.WAITING]), (0.0, [])])
def test_a_slow_reply_has_one_cue_and_a_quick_one_has_none(
    dialog,
    monkeypatch,
    seconds,
    cues,
):
    async def respond(_messages, _info):
        await asyncio.sleep(seconds)
        return ModelResponse(parts=[TextPart("готово")])

    monkeypatch.setattr(commands, "WAIT_SECONDS", 0.1)
    ready(dialog, monkeypatch, respond)
    with asyncio.Runner() as runner:
        dialog.limits = replace(dialog.limits, runner=runner)
        heard = talk(dialog, "Робот, питання", "повтори")
    assert heard == [*cues, "готово", "готово"]


def test_speech_during_generation_keeps_one_reply_and_history(dialog, monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    requests = []

    async def respond(messages, _info):
        requests.append(messages[-1].parts[-1].content)
        sim.talk(sim.now + 0.1, 1.2)
        sim.sleep(2)
        await asyncio.sleep(0.04)
        return ModelResponse(parts=[TextPart("готово")])

    ready(dialog, monkeypatch, respond)
    with asyncio.Runner() as runner:
        dialog.limits = replace(
            dialog.limits, runner=runner, cancelled=sim.capture.cancelled
        )
        assert dialog.respond("про Марс") == "готово"
    assert requests == ["про Марс"]
    assert dialog.chat.store.turn_count(*dialog.owner) == 1
    assert room.listen(1) == ""
    room.engine.transcribe_pcm.assert_not_called()


def test_access_loss_during_the_cue_cancels_the_slow_request(
    dialog,
    monkeypatch,
):
    events = []

    async def respond(messages, _info):
        events.append(messages[-1].parts[-1].content)
        if len(events) == 1:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                events.append("cancelled")
                raise
        return ModelResponse(parts=[TextPart("про Венеру")])

    monkeypatch.setattr(commands, "WAIT_SECONDS", 0.05)
    ready(dialog, monkeypatch, respond)
    with asyncio.Runner() as runner:
        dialog.limits = replace(dialog.limits, runner=runner)
        heard = talk(dialog, "Робот, про Марс", "Ні, про Венеру", interrupt_on=(1,))
    assert heard == [spoken.WAITING, "про Венеру"]
    assert events == ["про Марс", "cancelled", "Ні, про Венеру"]
    assert dialog.chat.store.turn_count(*dialog.owner) == 1


@pytest.mark.parametrize("ending", ["до побачення", ""])
def test_standby_is_announced_once(dialog, ending):
    heard = talk(dialog, "Робот", ending, "чужа розмова", SpeechTooLong("tv"), "ще")
    assert heard == [spoken.LISTENING, spoken.STANDBY]


def test_unusable_speech_asks_to_repeat_and_stays_awake(
    dialog,
    monkeypatch,
):
    monkeypatch.setattr(tools, "spoken_ukrainian_time", lambda: "час")
    heard = talk(
        dialog, "Робот", SpeechTooLong("long"), TranscriptionError("x"), "котра година"
    )
    assert heard == [
        spoken.LISTENING,
        spoken.TOO_LONG_CLIP,
        spoken.NOT_HEARD,
        "час",
    ]
    dialog.done = False
    with pytest.raises(TranscriptionError):
        talk(dialog, "Робот", *[TranscriptionError("broken")] * 3)


def test_name_alone_is_acknowledged_and_a_question_is_answered(
    dialog,
    monkeypatch,
):
    monkeypatch.setattr(tools, "spoken_ukrainian_time", lambda: "час")
    assert talk(dialog, "Робот!") == [spoken.LISTENING]
    dialog.done = False
    assert talk(dialog, "Робот, котра година?") == ["час"]


@pytest.mark.parametrize("question", ["Що ти вмієш?", "What can you do?"])
def test_help_mentions_memory_drafts_and_replay(dialog, question):
    text = dialog.respond(question)
    for phrase in ("запам'ятай", "що ти пам'ятаєш", "забудь", "чернетку", "Повтори"):
        assert phrase in text


def test_noise_without_words_keeps_listening(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    room.engine.transcribe_pcm.side_effect = ["", "Котра година?"]
    sim.talk(2.0, 0.4)
    sim.talk(4.0, 1.0)
    assert room.listen(10) == "Котра година?"


def test_waiting_cue_does_not_accept_a_replacement_request(monkeypatch):
    sim = RoomSim(gain=0)
    room = build(monkeypatch, sim)
    pcm, clip = reply(sim, 3)
    room.clips[spoken.WAITING] = clip
    monkeypatch.setitem(sys.modules, "sounddevice", sim)
    sim.talk(1.5, 1.2)
    room.speak(spoken.WAITING)
    assert sim.stream.played == pcm
    assert room.listen(1) == ""
    room.engine.transcribe_pcm.assert_not_called()
