"""Allowed agent tools.

These functions read the local clock only. They do not call the model,
use the terminal, or touch storage.
"""

from datetime import datetime

CLOCK_READ_FAILURE = "The local clock could not be read."


class ClockReadError(Exception):
    """The local system clock could not be read."""


def format_local_timestamp(moment: datetime) -> str:
    """Return an ISO 8601 timestamp with seconds and a numeric UTC offset."""
    if moment.utcoffset() is None:
        raise ValueError("A local timestamp needs a timezone offset.")
    return moment.isoformat(timespec="seconds")


def read_local_clock() -> datetime:
    """Return the current system-local time, including its UTC offset."""
    try:
        return _system_now().astimezone()
    except OSError as exc:
        raise ClockReadError(CLOCK_READ_FAILURE) from exc


def _system_now() -> datetime:
    return datetime.now()


def current_local_time() -> str:
    """Return the current local date and time.

    Use this tool for any question that needs the current date or time.
    Do not estimate the current time from prior knowledge.
    """
    return format_local_timestamp(read_local_clock())


# The Ukrainian Piper grapheme voice accepts letters. Spell out clock values
# so that it can pronounce the numbers even without a number normalizer.
_SMALL_NUMBERS = (
    "нуль",
    "одна",
    "дві",
    "три",
    "чотири",
    "п'ять",
    "шість",
    "сім",
    "вісім",
    "дев'ять",
    "десять",
    "одинадцять",
    "дванадцять",
    "тринадцять",
    "чотирнадцять",
    "п'ятнадцять",
    "шістнадцять",
    "сімнадцять",
    "вісімнадцять",
    "дев'ятнадцять",
)
_TENS = ("", "", "двадцять", "тридцять", "сорок", "п'ятдесят")


def _clock_amount(number: int, forms: tuple[str, str, str]) -> str:
    unit = number % 10
    if number < 20:
        words = _SMALL_NUMBERS[number]
    else:
        words = _TENS[number // 10]
        if unit:
            words += " " + _SMALL_NUMBERS[unit]
    noun = forms[2]
    if not 11 <= number % 100 <= 14:
        if unit == 1:
            noun = forms[0]
        elif 2 <= unit <= 4:
            noun = forms[1]
    return f"{words} {noun}"


def spoken_ukrainian_time() -> str:
    moment = read_local_clock()
    hours = _clock_amount(moment.hour, ("година", "години", "годин"))
    minutes = _clock_amount(moment.minute, ("хвилина", "хвилини", "хвилин"))
    return f"Зараз {hours} та {minutes}."
