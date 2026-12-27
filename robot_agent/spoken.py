"""Fixed spoken phrases and local parsing of short answers. Pure text only.

The phrases are Ukrainian because the local Piper voice is.
"""
# Ukrainian phrases and patterns are intentional.
# ruff: noqa: RUF001

import re

from robot_agent.chat import ActiveChat, Problem, SummaryOutcome
from robot_agent.voice_tools import normalize, shortcut

LOCAL_ONLY = {
    "тільки локально",
    "лише локально",
    "локально",
    "без хмари",
    "вимкни хмару",
}
LISTENING = "Слухаю."
WAITING = "Дай мені секунду."
STANDBY = "Я відпочиваю. Поклич мене, коли буду потрібен."
MANUAL_STANDBY = "До зустрічі. Натисни Enter, коли буду потрібен."
TOO_LONG_CLIP = "Це було задовго для мене. Скажи, будь ласка, коротше."
STT_FAILED = "Не вдалося розібрати мовлення. Поклич мене ще раз."
NOT_HEARD = "Не вдалося розібрати. Повтори, будь ласка."
UNCLEAR_REQUEST = "Не зрозумів, що зробити, тому нічого не змінив. Скажи інакше."
STORAGE_FAILED = "Збережені дані зараз недоступні. Спробуй трохи пізніше."
TURN_NOT_SAVED = "Не вдалося зберегти цю відповідь у розмові. Спробуй ще раз."
FACT_CHANGED = "Цей факт уже змінився або зник, тому я нічого не змінив."
NO_FACTS = "Я ще нічого не запам'ятав. Скажи «запам'ятай, що» і сам факт."
NO_MATCHING_FACTS = "Про це я нічого не пам'ятаю."
WHOLE_FACT = "Як правильно? Скажи весь факт."
WHICH_FACT = "Що саме запам'ятати? Скажи «запам'ятай, що» і сам факт."
NO_DRAFT = "Чернетки немає."
DRAFT_HINT = "Скажи «спробуй ще раз», «прочитай чернетку» або «видали чернетку»."
STALE_LIST = "Цей список уже застарів. Попроси показати його ще раз."
MISSING = {
    "memory": "Не знаходжу такого факту. Скажи «що ти пам'ятаєш», щоб почути список.",
    "session": "Не знаходжу такої розмови. Скажи «покажи мої розмови».",
    "profile": "Не знаходжу такого профілю. Скажи «покажи профілі».",
}
HELP = (
    "Можеш просто розмовляти зі мною. Скажи «запам'ятай, що» і факт, "
    "«що ти пам'ятаєш» або «забудь про» і тему. "
    "«Повтори» повторить мою відповідь. Якщо запит не вдався, скажи "
    "«спробуй ще раз», «прочитай чернетку» або «видали чернетку». "
    "Ще є «котра година», «покажи мої розмови» й «почни нову розмову». "
    "Дочекайся кінця відповіді. «До побачення» завершить розмову, "
    "а «заверши програму» вимкне."
)

SAVE = r"збережи|зберігай|запам'ятай|запам'ятовуй|save|remember"
UPDATE = r"зміни|змінюй|заміни|онови|change|update|replace"
DELETE = r"видали|видаляй|забудь|delete|forget|remove"
START = r"почни|починай|start"
OPEN = r"відкрий|відкривай|open"
CREATE = r"створи|створюй|create"
SWITCH = r"перейди|перемкни|switch"
SUMMARY_RESULTS = {
    SummaryOutcome.SAVED: "Підсумок збережено.",
    SummaryOutcome.PARTIAL: "Збережено частину підсумку.",
    SummaryOutcome.SKIPPED: "Підсумок пропущено.",
    SummaryOutcome.FAILED: "Не вдалося зберегти підсумок.",
}
SUMMARIZE = r"підсумуй|summarize"
RETRY = r"спробуй(?: ще раз| знову)?|try(?: again)?"

_YES = (
    r"(?:так|ага|угу|авжеж|звичайно|звісно|добре|гаразд|підтверджую|"
    r"yes|yeah|yep|sure|ok|okay|confirm)"
)
_POLITE = r"(?:будь ласка|прошу|please|do it|of course)"
_OBJECT = r"(?: (?:це|його|її|цей факт|факт|чернетку|it|this))?"
_GAP = r"[\s,.!]+"
_NO = re.compile(r"^(?:ні|не|no|not|don't|скасуй|скасувати|відміна|cancel|стоп|stop)\b")
_CORRECTION = re.compile(
    r"^\s*(?:ні|no)[\s,.!:—-]+(?:(?:краще|точніше|а|actually|rather)[\s,]+)*(?P<text>.+)$",
    re.IGNORECASE | re.DOTALL,
)
_NOT_A_FACT = re.compile(
    r"^(?:не|ні|no|not|don't|дякую|thanks|thank you|скасуй|cancel|пізніше|later)\b"
)
_VAGUE = frozenset({"", "це", "цей факт", "про це", "this", "that", "it"})


def approves(text: str, verbs: str = "") -> bool:
    """Accept a whole clear yes, optionally naming the proposed action."""
    more = f"{_YES}|{_POLITE}" + (f"|(?:{verbs}){_OBJECT}" if verbs else "")
    first = _YES + (f"|(?:{verbs}){_OBJECT}" if verbs else "")
    return bool(re.fullmatch(rf"(?:{first})(?:{_GAP}(?:{more}))*", normalize(text)))


def refuses(text: str) -> bool:
    return bool(_NO.match(normalize(text)))


def unchanged(answer: str) -> str:
    """Say why nothing was changed after an answer that was not an approval."""
    if not answer:
        return "Не почув відповіді, тому нічого не змінив."
    if refuses(answer):
        return "Добре, нічого не змінюю."
    return "Не почув чіткого «так», тому нічого не змінив."


def vague(text: str) -> bool:
    return normalize(text) in _VAGUE


def corrected(fact: str, answer: str) -> str | None:
    """Return the fact fixed by "no, ...", or None for a plain refusal.

    A short fix must end like the fact, so «чорний чай» can replace «зелений чай».
    Return an empty string when the whole fact is needed to be sure.
    """
    match = _CORRECTION.match(answer)
    if match is None:
        return None
    text = match["text"].strip(" .!?,…")
    command = shortcut(text)
    if command is not None:
        return command.text if command.name == "propose_memory_save" else None
    if vague(text) or _NOT_A_FACT.match(normalize(text)):
        return None
    words, new = fact.split(), text.split()
    if len(new) <= 2 and len(words) > len(new):
        if normalize(new[-1]) != normalize(words[-1]):
            return ""
        return " ".join([*words[: -len(new)], *new])
    return text


def spoken_problem(chat: ActiveChat) -> str:
    """Explain a failed turn and the next step, without technical details."""
    if chat.problem is Problem.REQUEST and not chat.draft_saved:
        return "Не вдалося отримати відповідь. Спробуй сказати ще раз."
    text = _PROBLEMS.get(chat.problem, "Не вдалося отримати відповідь.")
    return f"{text} Твої слова я зберіг. {DRAFT_HINT}" if chat.draft_saved else text


_LOCAL = "Пам'ять, чернетки й час працюють і без цього."
_PROBLEMS = {
    Problem.CONFIG: f"Розмову з моделлю ще не налаштовано. {_LOCAL}",
    Problem.DAILY_BUDGET: f"Ліміт запитів на сьогодні вичерпано. {_LOCAL}",
    Problem.SESSION_BUDGET: (
        "Ліміт цієї розмови вичерпано. Скажи «почни нову розмову»."
    ),
    Problem.USAGE: f"Не можу перевірити ліміт запитів. Перезапусти мене. {_LOCAL}",
    Problem.TOO_LONG: (
        "Це завелике для одного запиту. Скажи коротше або почни нову розмову."
    ),
    Problem.REQUEST: "Не вдалося отримати відповідь.",
}
