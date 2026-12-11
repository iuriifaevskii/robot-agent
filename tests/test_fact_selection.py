"""Saved facts can match by stem or by a distinctive exact keyword."""
# ruff: noqa: RUF001

import pytest

from robot_agent.context import select_fact_texts
from robot_agent.memory import MemoryRecord

_CAT = "Мого кота звати Піксель"
_JOB = "Я працюю програмістом у Львові"
_ENGLISH = "Anna likes green tea"
_COFFEE = "Люблю каву без цукру"


def _records(*texts: str) -> list[MemoryRecord]:
    return [
        MemoryRecord(f"m{i}", text, "2026-01-01", "2026-01-01")
        for i, text in enumerate(texts)
    ]


@pytest.mark.parametrize(
    ("fact", "question"),
    [
        (_CAT, "Як звали кота?"),
        (_CAT, "Як звати мого кота?"),
        (_JOB, "Де ти працюєш?"),
        (_ENGLISH, "Does Anna like tea?"),
    ],
)
def test_inflected_question_selects_the_fact(fact: str, question: str) -> None:
    assert select_fact_texts(question, _records(fact), 3) == [fact]


@pytest.mark.parametrize(
    ("fact", "question"),
    [
        ("Я живу в Харкові", "Де я живу?"),
        (_COFFEE, "Яку каву мені замовити?"),
        ("I live in Kharkiv", "Where do I live?"),
        ("I read novels and read comics", "What do I read?"),
    ],
)
def test_one_short_keyword_in_one_fact_is_enough(fact: str, question: str) -> None:
    assert select_fact_texts(question, _records(_CAT, fact), 3) == [fact]


def test_one_short_keyword_shared_by_two_facts_is_insufficient() -> None:
    records = _records(_COFFEE, "Замовляю каву вранці")
    assert select_fact_texts("Яку каву я п'ю?", records, 3) == []
    assert select_fact_texts("Каву без цукру?", records, 3) == [_COFFEE]


@pytest.mark.parametrize(
    ("fact", "question"),
    [
        (_COFFEE, "Який сьогодні день?"),
        ("Знаю, який автобус мені підходить", "Який сьогодні день?"),
        ("I remember where and when we met", "Where do I live and when?"),
        ("Пам'ятаю скільки коштував квиток", "Скільки днів у році?"),
    ],
)
def test_generic_question_words_cannot_recall_a_fact(fact: str, question: str) -> None:
    assert select_fact_texts(question, _records(fact), 3) == []


@pytest.mark.parametrize(
    "question",
    ["Скільки коштує кава?", "Котра година?", "Where does she live?", "Which one?"],
)
def test_unrelated_question_selects_nothing(question: str) -> None:
    records = _records(_CAT, _JOB, _ENGLISH)
    assert select_fact_texts(question, records, 3) == []


def test_caps_still_apply_to_stem_matches() -> None:
    records = _records(_CAT, "Кота годують вранці", "Кіт спить на кріслі")
    assert select_fact_texts("Як звали кота?", records, 1) == [_CAT]
