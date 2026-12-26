"""Spoken command policy with real SQLite and fake model/audio boundaries."""
# ruff: noqa: RUF001

import asyncio
from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic_ai import models
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart

from robot_agent import agent, cli, spoken, tools
from robot_agent.commands import Conversation
from robot_agent.context import summary_transcript
from robot_agent.duplex import Gate
from robot_agent.interrupt import Interrupted
from robot_agent.memory import list_memories, save_memory, update_memory
from robot_agent.objects import Observation
from robot_agent.storage import StorageError
from robot_agent.usage import SessionBudget, UsageCounts
from robot_agent.voice import VoiceError
from robot_agent.voice_loop import DEFAULT_WAKE, VoiceLoop, wake_request
from tests.test_cli import _configure, _isolate_env, _message_rows
from tests.test_tools import _LocalFunctionModel, _use_model
from tests.test_voice import FakeAudio, use_audio


@pytest.fixture
def dialog(monkeypatch):
    _isolate_env(monkeypatch)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    chat = cli._open_chat(cli.resolve_user(), 6)
    chat.missing_config = cli._missing_env()
    conversation = Conversation(chat, cli._request_limits(voice=True), "test-model")
    conversation.ask = Mock(return_value="Так.")
    return conversation


def facts(dialog):
    return [row.text for row in list_memories(dialog.chat.store, dialog.chat.user_id)]


def test_offline_manual_save_reads_back_without_enter_and_replays(monkeypatch):
    database = _isolate_env(monkeypatch)
    audio = FakeAudio(
        [
            "Запам'ятай, що я люблю чай.",
            "Так",
            "Покажи мої факти",
            "Повтори",
            "Вийди з програми",
        ]
    )
    use_audio(monkeypatch, audio, [""] * 4)
    cli.main(voice=True)
    assert audio.events[1] == ("speak", "Зберегти факт «я люблю чай»?")
    assert audio.events.count(("speak", "1. я люблю чай")) == 2
    assert _message_rows(database) == []
    reopened = cli._open_chat(cli.resolve_user(), 6)
    assert list_memories(reopened.store, reopened.user_id)[0].text == "я люблю чай"


def test_natural_phrasing_uses_a_real_output_tool_once(monkeypatch):
    database = _isolate_env(monkeypatch)
    _configure(monkeypatch)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    calls = []

    def respond(_messages, info):
        calls.append([tool.name for tool in info.output_tools])
        return ModelResponse(
            parts=[
                ToolCallPart("propose_memory_save", {"text": "я люблю чай"}, "save-1")
            ]
        )

    _use_model(monkeypatch, _LocalFunctionModel(respond))
    audio = FakeAudio(["Можеш занотувати, що я люблю чай?", "Так"])
    use_audio(monkeypatch, audio, ["", "/exit"])
    cli.main(voice=True)
    assert len(calls) == 1
    assert {"propose_memory_save", "exit_agent", "show_draft"} <= set(calls[0])
    assert "switch_profile" not in calls[0]
    assert audio.events[-1] == ("speak", "Зберіг: «я люблю чай».")
    rows = _message_rows(database)
    assert len(rows) == 1
    assert "tool-call" in rows[0][-1] and "tool-return" in rows[0][-1]


def test_control_tools_ignore_prose_and_negation(monkeypatch):
    _isolate_env(monkeypatch)
    _configure(monkeypatch)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    replies = iter(
        [
            TextPart("exit_agent"),
            ToolCallPart("exit_agent", {}, "quoted"),
            ToolCallPart("exit_agent", {}, "quit"),
        ]
    )
    _use_model(
        monkeypatch,
        _LocalFunctionModel(lambda _m, _i: ModelResponse(parts=[next(replies)])),
    )
    audio = FakeAudio(["Що це?", "не виходь", "Закрий застосунок, будь ласка"])
    use_audio(monkeypatch, audio, [""] * 4)
    cli.main(voice=True)
    assert audio.events == [
        "listen",
        ("speak", "exit_agent"),
        "listen",
        ("speak", spoken.UNCLEAR_REQUEST),
        "listen",
    ]


@pytest.mark.parametrize("reply", ["ні", "", "Можливо", "Так чи ні", "Так?", "Стоп"])
def test_no_stale_or_partial_approval(dialog, reply):
    dialog.ask.return_value = reply
    dialog.respond("Запам'ятай моє ім'я")
    dialog.respond("Так")
    dialog.respond("/memory save wrong")
    dialog.respond("не запам'ятовуй це")
    dialog.respond("Я люблю чай")
    assert facts(dialog) == []
    dialog.ask.assert_called_once()


def test_interrupt_or_context_change_cancels_before_writing(dialog):
    dialog.ask.side_effect = Interrupted
    with pytest.raises(Interrupted):
        dialog.respond("Запам'ятай каву")
    dialog.respond("Так")

    def switch(_question):
        dialog.chat.session_id = "other"
        return "так"

    dialog.ask.side_effect = switch
    dialog.respond("Запам'ятай чай")
    assert facts(dialog) == []


def test_write_error_or_changed_target_never_reports_success(dialog, monkeypatch):
    store = dialog.chat.store
    uid = dialog.chat.user_id
    key = save_memory(store, uid, "Test", "чай")

    def change(_question):
        update_memory(store, uid, key, "нова версія")
        return "так"

    dialog.ask.side_effect = change
    assert dialog.respond("Видали факт про чай") == spoken.FACT_CHANGED
    assert facts(dialog) == ["нова версія"]
    fail = Mock(side_effect=StorageError("disk"))
    monkeypatch.setattr(store, "save_memory", fail)
    dialog.ask.side_effect = ["так", "ні"]
    assert dialog.respond("Запам'ятай чай") == "Добре, нічого не змінюю."
    assert dialog.ask.call_args.args == ("Не вдалося зберегти. Спробувати ще раз?",)
    fail.assert_called_once()
    dialog.ask.side_effect = None
    assert dialog.respond("Запам'ятай чай") == "Не вдалося зберегти. Спробуй пізніше."
    assert fail.call_count == 4


def test_memory_search_selection_and_confirmation_are_separate(dialog):
    for fact in ["люблю каву", "купити каву"]:
        dialog.respond(f"Запам'ятай {fact}")
    assert dialog.respond("Знайди факт про каву") == "1. купити каву. 2. люблю каву"
    dialog.respond("Зміни факт два на приготувати каву")
    assert "приготувати каву" in facts(dialog)
    dialog.ask.side_effect = ["другий", "ні", "один", "так"]
    dialog.respond("Видали факт про каву")
    assert len(facts(dialog)) == 2
    dialog.respond("Видали факт про каву")
    assert facts(dialog) == ["приготувати каву"]


def test_direct_memory_changes_only_ask_to_resolve_ambiguity(dialog):
    dialog.confirmations = False
    assert dialog.respond("Запам'ятай чорний чай") == "Зберіг: «чорний чай»."
    dialog.respond("Запам'ятай зелений чай")
    dialog.ask.return_value = "другий"
    assert dialog.respond("Зміни факт чай на каву") == "Оновив: «каву»."
    assert dialog.respond("Видали факт про каву") == "Готово, цей факт видалено."
    assert facts(dialog) == ["зелений чай"]
    dialog.ask.assert_called_once()
    assert "Назви номер" in dialog.ask.call_args.args[0]


def test_no_automatic_retry_or_write_after_interruption(dialog, monkeypatch):
    dialog.confirmations = False
    fail = Mock(side_effect=StorageError("disk"))
    monkeypatch.setattr(dialog.chat.store, "save_memory", fail)
    assert dialog.respond("Запам'ятай чай") == "Не вдалося зберегти. Спробуй пізніше."
    dialog.limits = replace(dialog.limits, cancelled=Mock(side_effect=[False, True]))
    with pytest.raises(Interrupted):
        dialog.respond("Запам'ятай каву")
    fail.assert_called_once()
    dialog.ask.assert_not_called()


def test_unclear_words_cannot_change_a_fact_without_confirmation(dialog):
    dialog.confirmations = False
    dialog.respond("Запам'ятай чай")
    for phrase in (
        "Видали факт про чай?",
        "Зміни факт чай на це",
        "Запам'ятай це",
        "Забудь про чайник",
        "Забудь не чай",
    ):
        dialog.respond(phrase)
    assert facts(dialog) == ["чай"]
    dialog.ask.assert_not_called()


@pytest.mark.parametrize(
    "command",
    [
        agent.Command("propose_memory_delete", "чай"),
        agent.Command("propose_memory_update", "чай", "кава"),
        agent.Command("propose_memory_save", text="кава"),
        agent.Command("new_session"),
        agent.Command("discard_draft"),
        agent.Command("retry_draft"),
        agent.Command("summarize_and_exit"),
    ],
)
def test_model_cannot_initiate_changes_without_prompts(dialog, monkeypatch, command):
    dialog.confirmations = False
    dialog.respond("Запам'ятай чай")
    owner = dialog.owner
    dialog.chat.store.save_draft(*owner, "чернетка")
    propose = Mock(return_value=command)
    monkeypatch.setattr("robot_agent.commands.complete_turn", propose)
    assert dialog.respond("Мені подобається чай і кава") == spoken.UNCLEAR_REQUEST
    propose.assert_called_once()
    dialog.ask.assert_not_called()
    assert dialog.owner == owner and not dialog.done
    assert facts(dialog) == ["чай"]
    assert dialog.chat.store.load_draft(*owner) == "чернетка"


@pytest.mark.parametrize("confirmations", [True, False])
def test_sessions_drafts_and_summary_exit(dialog, monkeypatch, confirmations):
    dialog.confirmations = confirmations
    chat = dialog.chat
    old = chat.session_id
    chat.store.save_draft(*dialog.owner, "вийди з програми")
    assert "Чернетка: «вийди з програми»." in dialog.respond("Прочитай чернетку")
    assert not dialog.done
    dialog.last_reply = "private"
    dialog.respond("Почни нову розмову")
    assert chat.session_id != old and not dialog.last_reply
    assert dialog.respond("Прочитай чернетку") == "Чернетки немає."
    assert "2." in dialog.respond("Покажи мої розмови")
    dialog.respond("Повернись до другої розмови")
    assert chat.session_id == old
    dialog.respond("Видали чернетку")
    assert chat.store.load_draft(*dialog.owner) is None
    summarize = Mock()
    monkeypatch.setattr("robot_agent.commands.final_summary", summarize)
    if confirmations:
        dialog.ask.side_effect = ["ні", "так"]
        dialog.respond("Підсумуй \u0456 вийди")
        assert not dialog.done
    dialog.respond("Підсумуй \u0456 вийди")
    assert dialog.done
    if not confirmations:
        dialog.ask.assert_not_called()
    summarize.assert_called_once()


def test_profile_tools_are_opt_in_and_clear_old_choices(dialog):
    assert "вимкнено" in dialog.respond("Які є профілі?")
    dialog.limits = replace(dialog.limits, voice_profiles=True)
    dialog.respond("Запам'ятай чай")
    dialog.respond("Створи профіль Марія")
    assert facts(dialog) == ["чай"]
    assert "Марія" in dialog.respond("Які є профілі?")
    dialog.respond("Перемкнись на профіль Марія")
    assert dialog.chat.display_name == "Марія"
    assert not dialog.choices and facts(dialog) == []


class Room:
    def __init__(self, speech, interrupt_on=()):
        self.speech = iter(speech)
        self.capture = SimpleNamespace(
            received=float("inf"), short_reply=nullcontext, gate=Gate()
        )
        self.spoken = []
        self.interrupt_on = interrupt_on

    def listen(self, _timeout, _prompt=""):
        return next(self.speech)

    def speak(self, text):
        self.spoken.append(text)
        if len(self.spoken) in self.interrupt_on:
            raise Interrupted


def test_wake_sleep_replay_and_barge_in_without_duplicate_turns(dialog, monkeypatch):
    room = Room(
        [
            "це робот",
            "Robot!",
            "котра година",
            "повтори",
            "стоп",
            "до побачення",
            "котра година",
            "Робот, нове питання",
            "ще одне",
            "",
            "зайве",
            "Robot, заверши програму",
        ],
        interrupt_on=(3, 5),
    )
    monkeypatch.setattr(tools, "spoken_ukrainian_time", lambda: "час")
    complete = Mock(side_effect=["перша", "друга"])
    monkeypatch.setattr("robot_agent.commands.complete_turn", complete)
    dialog.limits = replace(dialog.limits, cancelled=lambda: False)
    VoiceLoop(room, dialog, Mock()).hands_free(DEFAULT_WAKE, 10)
    assert room.spoken == [
        "Слухаю.",
        "час",
        "час",
        spoken.STANDBY,
        "перша",
        "друга",
        spoken.STANDBY,
    ]
    assert [c.args[1] for c in complete.call_args_list] == ["нове питання", "ще одне"]
    assert dialog.done
    assert wake_request("Robot, тест", "Оріон") is None
    assert wake_request("Оріон, тест", "Оріон") == "тест"


def test_approval_must_start_after_readback_and_stop_stays_local(dialog, monkeypatch):
    room = Room(
        [
            "Robot, запам'ятай чай",
            "так",
            "запам'ятай каву",
            "стоп",
            "скажи, котра година?",
            "заверши програму",
        ]
    )
    room.capture.received = 0
    dialog.limits = replace(dialog.limits, cancelled=lambda: False)
    monkeypatch.setattr(tools, "spoken_ukrainian_time", lambda: "час")
    VoiceLoop(room, dialog, Mock()).hands_free(DEFAULT_WAKE, 30)
    assert facts(dialog) == []
    assert room.spoken == ["Зберегти факт «чай»?", "Зберегти факт «каву»?", "час"]


def test_new_request_during_confirmation_is_processed_once(dialog, monkeypatch):
    room = Room(["Robot, запам'ятай чай", "котра година?", "заверши програму"])
    dialog.limits = replace(dialog.limits, cancelled=lambda: False)
    monkeypatch.setattr(tools, "spoken_ukrainian_time", lambda: "час")
    VoiceLoop(room, dialog, Mock()).hands_free(DEFAULT_WAKE, 30)
    assert room.spoken == ["Зберегти факт «чай»?", "час"]
    assert not facts(dialog)


def test_async_model_cancellation_keeps_history_and_accepts_next_turn(
    dialog, monkeypatch
):
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    dialog.chat.missing_config = ()
    events = []

    async def respond(_messages, _info):
        events.append("request")
        if len(events) == 1:
            try:
                await asyncio.sleep(10)
            except asyncio.CancelledError:
                events.append("cancel")
                raise
        return ModelResponse(parts=[TextPart("fresh")])

    model = _LocalFunctionModel(respond)
    real = agent.Agent
    monkeypatch.setattr(agent, "Agent", lambda _name, **kw: real(model, **kw))
    with asyncio.Runner() as runner:
        dialog.limits = replace(
            dialog.limits, runner=runner, cancelled=lambda: events == ["request"]
        )
        with pytest.raises(Interrupted):
            dialog.respond("old question")
        assert not dialog.chat.history
        assert dialog.chat.store.turn_count(*dialog.owner) == 0
        assert dialog.respond("new question") == "fresh"
        assert dialog.chat.store.turn_count(*dialog.owner) == 1
    assert events == ["request", "cancel", "request"]


def test_rejected_model_proposal_is_private_after_restart(monkeypatch):
    database = _isolate_env(monkeypatch)
    _configure(monkeypatch)
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
    call = ToolCallPart("propose_memory_save", {"text": "private fact"}, "step-1")
    # Force a validation retry before the real proposal.
    invalid = ToolCallPart("propose_memory_save", {}, "rejected")
    calls = iter([invalid, call])
    model = _LocalFunctionModel(lambda _m, _i: ModelResponse(parts=[next(calls)]))
    _use_model(monkeypatch, model)
    audio = FakeAudio(["Please note this private fact", "no"])
    use_audio(monkeypatch, audio, ["", "/exit"])
    cli.main(voice=True)
    assert audio.events[-1] == ("speak", "Добре, нічого не змінюю.")
    [(session, _, body)] = _message_rows(database)
    assert body.count("step-1") == 2 and "rejected" not in body
    assert "Proposal only" in body and "private fact" not in body
    chat = cli._open_chat(cli.resolve_user(), 6)
    assert chat.session_id == session and chat.history
    assert "private fact" not in summary_transcript(chat.history)
    assert chat.store.load_draft(chat.user_id, session) is None
    assert not list_memories(chat.store, chat.user_id)


def test_ambiguous_choice_cannot_select_a_fact(dialog):
    dialog.respond("Запам'ятай чай")
    dialog.respond("Запам'ятай чорний чай")
    dialog.ask.reset_mock()
    dialog.ask.side_effect = ["не другий, перший", "так"]
    assert dialog.respond("Видали факт про чай") == "Добре, нічого не змінюю."
    dialog.ask.assert_called_once()
    assert len(facts(dialog)) == 2


def test_explicit_save_can_include_a_negative_preference(dialog):
    dialog.respond("Запам'ятай, що я не хочу цукру")
    assert facts(dialog) == ["я не хочу цукру"]


@pytest.mark.parametrize(
    "phrase", ["Привіт", "Поясни, як вийти", "Повернись до теми", "Зупини озвучення"]
)
def test_unrelated_request_cannot_trigger_model_exit(dialog, monkeypatch, phrase):
    output = Mock(return_value=agent.Command("exit_agent"))
    monkeypatch.setattr("robot_agent.commands.complete_turn", output)
    assert dialog.respond(phrase) == spoken.UNCLEAR_REQUEST
    output.assert_called_once()
    assert not dialog.done


def test_question_replaces_proposal_and_interrupted_playback_is_saved_once(
    dialog, monkeypatch
):
    question = "Чому небо блакитне?"
    room = Room(
        ["Robot, запам'ятай чай", question, "повтори", "заверши програму"],
        interrupt_on=(2,),
    )
    dialog.limits = replace(dialog.limits, cancelled=lambda: False)
    dialog.chat.missing_config = ()
    _configure(monkeypatch)
    model = _LocalFunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart("Sky")]))
    _use_model(monkeypatch, model)
    VoiceLoop(room, dialog, Mock()).hands_free(DEFAULT_WAKE, 30)
    assert room.spoken == ["Зберегти факт «чай»?", "Sky", "Sky"]
    assert not facts(dialog)
    assert dialog.chat.store.turn_count(*dialog.owner) == 1
    restored = dialog.chat.store.load_recent(*dialog.owner, 6)
    assert summary_transcript(restored) == f"User: {question}\nAssistant: Sky"


def test_playback_error_and_simultaneous_onset_do_not_end_loop(dialog):
    room = Room(["Robot", "заверши програму"])
    onset = False

    def fail(_text):
        nonlocal onset
        onset = True
        raise VoiceError("playback failed")

    def listen(_timeout, _prompt=""):
        nonlocal onset
        onset = False
        return next(room.speech)

    room.listen = listen
    room.speak = fail
    dialog.limits = replace(dialog.limits, cancelled=lambda: onset)
    VoiceLoop(room, dialog, Mock()).hands_free(DEFAULT_WAKE, 10)
    assert dialog.done


@pytest.mark.parametrize("failed", [False, True])
def test_late_run_counts_usage_without_replacing_history_or_draft(
    dialog, monkeypatch, failed
):
    chat = dialog.chat
    chat.missing_config = ()
    chat.session_budget = SessionBudget(max_requests=5)
    chat.save_failed_input = True
    chat.store.save_draft(*dialog.owner, "prior")
    interrupted = False

    def finish(*_args):
        nonlocal interrupted
        interrupted = True
        usage = UsageCounts(1, 10, 2)
        if failed:
            raise agent.AgentRequestError("failed", usage)
        return agent.ModelReply("late", [], [], usage)

    dialog.limits = replace(dialog.limits, cancelled=lambda: interrupted)
    monkeypatch.setattr("robot_agent.chat.request_reply", finish)
    with pytest.raises(Interrupted):
        dialog.respond("old")
    assert chat.store.session_usage(*dialog.owner) == (1, 10, 2)
    assert chat.store.load_draft(*dialog.owner) == "prior"
    assert not chat.history and chat.store.turn_count(*dialog.owner) == 0


def test_hands_free_ctrl_c_propagates_to_device_cleanup(dialog, monkeypatch):
    dialog.limits = replace(dialog.limits, cancelled=lambda: False)
    dialog.chat.missing_config = ()
    dialog.chat.save_failed_input = True
    monkeypatch.setattr(
        "robot_agent.chat.request_reply", Mock(side_effect=KeyboardInterrupt)
    )
    with pytest.raises(KeyboardInterrupt):
        dialog.respond("old")
    assert dialog.chat.store.load_draft(*dialog.owner) is None


@pytest.mark.parametrize("early", ["так", "підтверджую", "другий", "Robot, yes"])
def test_barging_into_readback_keeps_decisions_out_of_chat(dialog, monkeypatch, early):
    room = Room(
        ["Robot, запам'ятай чай", early, "повтори", "заверши програму"],
        interrupt_on=(1,),
    )
    dialog.last_reply = "Продовжити?"
    dialog.limits = replace(dialog.limits, cancelled=lambda: False)
    complete = Mock()
    monkeypatch.setattr("robot_agent.commands.complete_turn", complete)
    VoiceLoop(room, dialog, Mock()).hands_free(DEFAULT_WAKE, 10)
    complete.assert_not_called()
    assert room.spoken == ["Зберегти факт «чай»?", "Продовжити?"]
    assert not facts(dialog)


def test_explicit_visual_questions_and_excluded_phrases(dialog, monkeypatch):
    _configure(monkeypatch)
    dialog.chat.missing_config = ()
    dialog.look = Mock(return_value=Observation("Схоже, це телефон.", "телефон"))
    calls = []

    def respond(_messages, info):
        tools = {tool.name for tool in info.output_tools}
        calls.append(tools)
        if "identify_object" in tools:
            return ModelResponse(parts=[ToolCallPart("identify_object", {}, "one")])
        return ModelResponse(parts=[TextPart("ok")])

    _use_model(monkeypatch, _LocalFunctionModel(respond))
    for phrase in ("Не визначай, що я тримаю", "Переклади «Що це?»", "А зараз?"):
        assert dialog.respond(phrase) == "ok"
    assert all("identify_object" not in names for names in calls)
    dialog.look.assert_not_called()
    assert dialog.respond("Визнач, який предмет я тримаю?") == "Схоже, це телефон."
    assert calls[-1] == {"identify_object", "clarify_object"}
    assert len(calls) == 4
    dialog.look.assert_called_once_with(True)
    assert "телефон" not in str(dialog.chat.history)


def test_object_followup_expires_and_cannot_cross_sessions(dialog, monkeypatch):
    monkeypatch.setattr("robot_agent.commands.OBJECT_SECONDS", 0)
    dialog.look = Mock(return_value=Observation("чашка", "чашка"))
    assert dialog.respond("Що я зараз тримаю в руці?") == "чашка"
    assert "Уточни" in dialog.respond("А зараз?")
    monkeypatch.setattr("robot_agent.commands.OBJECT_SECONDS", 15)
    assert dialog.respond("Що це?") == "чашка"
    dialog.respond("Почни нову розмову")
    assert dialog.respond("А зараз?") != "чашка"
    assert dialog.look.call_count == 2


@pytest.fixture
def robot(dialog, monkeypatch):
    _configure(monkeypatch)
    dialog.chat.missing_config = ()
    dialog.registered = True
    dialog.look = Mock(return_value=Observation("Схоже, це телефон.", "телефон"))
    return dialog


@pytest.mark.parametrize(
    ("phrase", "held"),
    [
        ("Дивись, що я купив сьогодні!", False),
        ("Вгадай, що я тобі приніс", False),
        ("Заціни мою нову знахідку", False),
        ("Бачиш цю річ у моїй руці?", True),
    ],
)
def test_choose_one_local_check_from_the_normal_tool_set(
    robot, monkeypatch, phrase, held
):
    calls = []

    def propose(_messages, info):
        calls.append({tool.name for tool in info.output_tools})
        return ModelResponse(parts=[ToolCallPart("identify_object", {}, "look")])

    _use_model(monkeypatch, _LocalFunctionModel(propose))
    assert robot.respond(phrase) == "Схоже, це телефон."
    assert len(calls) == 1
    assert {"identify_object", "list_sessions", "propose_memory_save"} <= calls[0]
    assert "switch_profile" not in calls[0]
    assert robot.respond("Повтори") == "Ще немає відповіді."
    robot.look.assert_called_once_with(held)
    assert not facts(robot)
    assert "телефон" not in str(robot.chat.store.load_recent(*robot.owner, 6))


def test_chat_or_propose_a_confirmed_action_without_looking(robot, monkeypatch):
    parts = iter(
        [
            TextPart("Розкажи про фільм."),
            ToolCallPart("propose_memory_save", {"text": "я люблю чай"}, "save"),
        ]
    )
    _use_model(
        monkeypatch,
        _LocalFunctionModel(lambda _m, _i: ModelResponse(parts=[next(parts)])),
    )
    assert robot.respond("Вгадай, що я думаю про фільм") == "Розкажи про фільм."
    robot.ask.return_value = "Ні"
    robot.respond("Занотуй на майбутнє, що я люблю чай")
    robot.ask.assert_called_once_with("Зберегти факт «я люблю чай»?")
    assert not facts(robot)
    robot.look.assert_not_called()


def test_unrelated_or_denied_proposal_and_draft_cannot_look(robot, monkeypatch):
    offered = []

    def propose(_messages, info):
        available = any(tool.name == "identify_object" for tool in info.output_tools)
        offered.append(available)
        call = ToolCallPart("identify_object", {}, "look")
        return ModelResponse(parts=[call if available else TextPart("ok")])

    _use_model(monkeypatch, _LocalFunctionModel(propose))
    robot.ask.return_value = "Ні"
    robot.respond("Будь ласка, не дивись, що я купив")
    robot.respond("Мені потрібна порада щодо камери")
    robot.respond("Вчора я дивився кіно")
    robot.chat.store.save_draft(*robot.owner, "Вгадай, що я тобі приніс")
    robot.respond("Спробуй ще раз")
    robot.look.assert_not_called()
    robot.look = None
    robot.respond("Розкажи про космос")
    assert offered == [False, True, True, False]


@pytest.mark.parametrize(
    "request_text",
    [
        "Дивись, що я купив сьогодні",
        "Заціни мою нову знахідку",
        "Бачиш цю річ у моїй руці?",
        "What is in my hand?",
    ],
)
def test_visual_guess_is_neither_spoken_nor_saved(robot, monkeypatch, request_text):
    _use_model(
        monkeypatch,
        _LocalFunctionModel(lambda _m, _i: ModelResponse(parts=[TextPart("пес")])),
    )
    assert robot.respond(request_text) == spoken.UNCLEAR_REQUEST
    assert robot.chat.store.turn_count(*robot.owner) == 0
    robot.look.assert_not_called()


def test_recent_label_answers_a_follow_up_without_persistence(robot, monkeypatch):
    requests = []

    def reply(messages, info):
        requests.append(messages[-1].instructions)
        assert all(tool.name != "identify_object" for tool in info.output_tools)
        return ModelResponse(parts=[TextPart("Це телефон для дзвінків.")])

    _use_model(monkeypatch, _LocalFunctionModel(reply))
    robot.chat.session_budget = SessionBudget(max_requests=5)
    loop = VoiceLoop(FakeAudio([]), robot, Mock())
    loop._turn("Що це?")
    loop._turn("А як ним користуватися?")
    assert len(requests) == 1 and "category «телефон»" in requests[0]
    assert "Схоже, це" not in requests[0]
    robot.look.assert_called_once_with(False)
    assert "телефон" not in robot.respond("Повтори")
    assert robot.chat.store.session_usage(*robot.owner)[0] == 1
    assert not robot.chat.history and not facts(robot)
    assert not summary_transcript(robot.chat.store.load_recent(*robot.owner, 6))


def test_fresh_or_ambiguous_check_replaces_the_previous_item(robot):
    robot.look.side_effect = [
        Observation("телефон", "телефон"),
        Observation("чашка", "чашка"),
        Observation("Покажи ще раз."),
    ]
    robot.chat.missing_config = ("OPENAI_MODEL",)
    assert robot.respond("Що це?") == "телефон"
    assert robot.respond("А зараз?") == "чашка"
    assert "чашка" in robot.respond("Що ти щойно бачив?")
    assert robot.respond("А зараз?") == "Покажи ще раз."
    assert "чашка" not in robot.respond("Що ти щойно бачив?")
    assert robot.look.call_count == 3


@pytest.mark.parametrize("reason", ["timeout", "owner", "session", "stop", "interrupt"])
def test_sighting_does_not_survive_a_boundary(robot, monkeypatch, reason):
    if reason == "timeout":
        monkeypatch.setattr("robot_agent.commands.OBJECT_SECONDS", 0)
    robot.respond("Що це?")
    if reason == "owner":
        robot.chat.user_id = "different"
    if reason == "session":
        robot.chat.session_id = "another"
    if reason == "stop":
        robot.respond("Стоп")
    if reason == "interrupt":
        robot.look.side_effect = Interrupted
        with pytest.raises(Interrupted):
            robot.respond("Що це?")
    assert "телефон" not in robot.respond("Що ти щойно бачив?")


def test_explicit_correction_and_save_read_back_only_the_speakers_words(robot):
    robot.chat.missing_config = ("OPENAI_MODEL",)
    robot.respond("Що це?")
    robot.respond("Ні, це iPhone.")
    assert not facts(robot)
    robot.ask.assert_not_called()
    request = "Так, це iPhone. Запам’ятай, що я його купив."
    for answer in ("Ні", "Так"):
        robot.respond("Що це?")
        robot.ask.return_value = answer
        robot.respond(request)
        robot.ask.assert_called_with("Зберегти факт «iPhone — я його купив»?")
        assert facts(robot) == ([] if answer == "Ні" else ["iPhone — я його купив"])


def test_unfamiliar_invitation_needs_spoken_clarification(robot, monkeypatch):
    def propose(_messages, _info):
        return ModelResponse(parts=[ToolCallPart("identify_object", {}, "look")])

    _use_model(monkeypatch, _LocalFunctionModel(propose))
    assert robot.respond("Упізнаєш мій сюрприз?") == "Схоже, це телефон."
    robot.ask.assert_called_once_with("Подивитися на предмет зараз?")
    robot.look.assert_called_once_with(False)


def test_model_guess_cannot_open_camera_when_prompts_are_off(robot, monkeypatch):
    robot.confirmations = False
    propose = Mock(return_value=agent.Command("identify_object"))
    monkeypatch.setattr("robot_agent.commands.complete_turn", propose)
    assert robot.respond("Упізнаєш мій сюрприз?") == spoken.UNCLEAR_REQUEST
    robot.ask.assert_not_called()
    robot.look.assert_not_called()


def test_no_offline_activation_for_reported_or_past_speech(robot):
    robot.chat.missing_config = ("OPENAI_MODEL",)
    for phrase in (
        "Він питав, що в мене в руці",
        "Ти пам'ятаєш, що я тримаю слово?",
        "У мене болить у руці",
        "Do you remember what I bought yesterday?",
        "What I bought yesterday was a book.",
    ):
        robot.respond(phrase)
    robot.look.assert_not_called()
    robot.respond("Вгадай, що я тобі приніс")
    robot.look.assert_called_once_with(False)


def test_unrelated_questions_and_denials_do_not_receive_a_sighting(robot, monkeypatch):
    def answer(messages, _info):
        assert "телефон" not in str(messages)
        return ModelResponse(parts=[TextPart("Гаразд.")])

    _use_model(monkeypatch, _LocalFunctionModel(answer))
    for text in (
        "Я щойно повернувся з роботи",
        "Мій кіт хворіє, як йому допомогти?",
        "Не говори більше про нього",
        "Переклади «Як ним користуватися?»",
        "Це приклад запам'ятай, що я його купив",
        "Це iPhone не запам'ятай що я його купив",
    ):
        robot.respond("Що це?")
        assert robot.respond(text) == "Гаразд."
        assert "телефон" not in robot.respond("Що ти щойно бачив?")
    assert not facts(robot)
    robot.ask.assert_not_called()


@pytest.mark.parametrize(
    "phrase",
    [
        "Запам’ятай мій голос",
        "Запамятай, будь ласка, мій голос.",
        "Запам’ятай, як звучить мій голос.",
        "Зареєструй мій голос",
        "Хочу зареєструвати голос",
        "Запам’ятай мій голос на майбутнє",
        "Хочу, щоб ти впізнавав мене за голосом",
        "Please remember my voice",
        "Can you register my voice?",
        "I want you to recognize me by my voice.",
    ],
)
def test_spoken_enrollment_is_local_and_never_a_memory_or_replay(dialog, phrase):
    dialog.enroll_voice = Mock(return_value="Готово.")
    assert "режим робота" in dialog.respond(phrase)
    dialog.enroll_voice.assert_not_called()
    dialog.registered = True
    audio = FakeAudio([])
    loop = VoiceLoop(audio, dialog, Mock())
    loop._turn(phrase)
    loop._turn("Повтори")
    dialog.enroll_voice.assert_called_once_with()
    assert audio.events == [("speak", "Готово."), ("speak", "Ще немає відповіді.")]
    assert not facts(dialog)
    assert not dialog.chat.history


@pytest.mark.parametrize(
    "phrase",
    ["Запам’ятай, що мій голос змінився.", "Remember that my voice gets tired"],
)
def test_a_fact_about_voice_is_still_a_fact(dialog, phrase):
    dialog.registered = True
    dialog.enroll_voice = Mock()
    dialog.respond(phrase)
    dialog.enroll_voice.assert_not_called()
    dialog.ask.assert_called_once()
    assert len(facts(dialog)) == 1


def test_only_an_eligible_live_request_can_open_spoken_consent(robot, monkeypatch):
    calls = []
    robot.enroll_voice = Mock(return_value="Відмову прийнято.")

    def propose(_messages, info):
        offered = any(
            tool.name == "request_voice_enrollment" for tool in info.output_tools
        )
        calls.append(offered)
        if offered:
            return ModelResponse(
                parts=[ToolCallPart("request_voice_enrollment", {}, "offer")]
            )
        return ModelResponse(parts=[TextPart("Гаразд.")])

    _use_model(monkeypatch, _LocalFunctionModel(propose))
    text = "Давай налаштуємо перевірку за моїм голосом"
    assert robot.respond(text) == "Гаразд."
    assert calls == [False]
    robot.offer_voice_enrollment = True
    for phrase in (
        "Будь ласка, не реєструй мій голос.",
        "Переклади «Зареєструй мій голос»",
        "Він попросив зареєструвати мій голос",
        "Я люблю чай",
    ):
        assert robot.respond(phrase) == spoken.UNCLEAR_REQUEST
    robot.chat.store.save_draft(*robot.owner, text)
    robot.respond("Спробуй ще раз")
    robot.enroll_voice.assert_not_called()
    assert robot.respond(text) == "Відмову прийнято."
    robot.enroll_voice.assert_called_once_with()
    assert calls == [False, True, True, True, True, True]
    assert "Відмову прийнято." not in str(robot.chat.store.load_recent(*robot.owner, 6))
    assert not facts(robot)


def test_voice_setup_cannot_be_redirected_to_a_memory_proposal(robot, monkeypatch):
    def propose(_messages, _info):
        call = ToolCallPart("propose_memory_save", {"text": "мій голос"}, "save")
        return ModelResponse(parts=[call])

    _use_model(monkeypatch, _LocalFunctionModel(propose))
    assert robot.respond("Навчися впізнавати мій голос") == spoken.UNCLEAR_REQUEST
    robot.ask.assert_not_called()
    assert not facts(robot)


@pytest.mark.parametrize(
    "text",
    [
        "Не повертай голову ліворуч",
        "Що означає «поверни голову вліво»?",
        "Скажи: поверни голову вправо",
        "Поверни голову на 90 градусів",
        "Подивись ліворуч і вгору",
    ],
)
def test_examples_negations_and_raw_angles_do_not_move_neck(dialog, text):
    dialog.registered = True
    dialog.neck = Mock()
    dialog.respond(text)
    dialog.neck.command.assert_not_called()
    dialog.neck.stop.assert_not_called()


def test_discuss_held_item_looks_first_then_shares_only_the_label(robot, monkeypatch):
    requests = []

    def reply(messages, _info):
        requests.append(messages[-1].instructions)
        return ModelResponse(parts=[TextPart("З нього можна дзвонити.")])

    _use_model(monkeypatch, _LocalFunctionModel(reply))
    assert robot.respond("Розкажи про те, що я тримаю.") == "З нього можна дзвонити."
    robot.look.assert_called_once_with(True)
    assert len(requests) == 1 and "category «телефон»" in requests[0]
    assert robot.chat.store.turn_count(*robot.owner) == 0
    robot.look.return_value = Observation("Покажи ще раз.")
    question = "Давай поговоримо про предмет у мене в руках"
    assert robot.respond(question) == "Покажи ще раз."
    assert len(requests) == 1


def test_offline_discussion_of_current_item_stays_local(dialog):
    dialog.registered = True
    dialog.look = Mock(return_value=Observation("Схоже, це книга.", "книга"))
    assert dialog.respond("Поговорімо про річ, яку я тримаю") == "Схоже, це книга."
    dialog.look.assert_called_once_with(True)
