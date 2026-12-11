"""Saved facts are matched by word stem, so inflected forms still recall them."""
# ruff: noqa: RUF001

import pytest

from robot_agent.context import select_fact_texts
from robot_agent.memory import MemoryRecord

_CAT = "Мого кота звати Піксель"
_JOB = "Я працюю програмістом у Львові"
_ENGLISH = "Anna likes green tea"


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
    "question",
    ["Скільки коштує кава?", "Котра година?", "Where does she live?", "Which one?"],
)
def test_unrelated_question_selects_nothing(question: str) -> None:
    records = _records(_CAT, _JOB, _ENGLISH)
    assert select_fact_texts(question, records, 3) == []


def test_caps_still_apply_to_stem_matches() -> None:
    records = _records(_CAT, "Кота годують вранці", "Кіт спить на кріслі")
    assert select_fact_texts("Як звали кота?", records, 1) == [_CAT]
