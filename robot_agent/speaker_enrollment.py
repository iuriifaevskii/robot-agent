"""One local enrollment dialogue on the existing hands-free microphone."""

import re
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING

from robot_agent.interrupt import Interrupted
from robot_agent.voice import UKRAINIAN_DIGITS

if TYPE_CHECKING:
    from robot_agent.duplex import DuplexVoice
    from robot_agent.speaker import SpeakerModel, Vector

PHRASES = (
    "Сьогодні вранці я відчинив вікно та почув спів птахів.",
    "Дорогою додому ми зайшли до маленької кав'ярні біля парку.",
    "Наступних вихідних друзі планують поїхати до Карпат.",
)
SAMPLE_SECONDS = 15
CODE_PREFIX = "підтверджую код"
CODE_REPLY = re.compile(r"\b" + CODE_PREFIX.replace(" ", r"[\W_]+") + r"\b")
_CANCEL = re.compile(
    r"\b(?:ні|не|стоп|стій|скасуй|скасувати|зупинись|зупинися|замовкни|досить|"
    r"stop|cancel|no|not|don't)\b",
    re.I,
)
_CONSENT = (
    "Можу перевіряти твій голос після розпізнавання обличчя. "
    "Для цього попрошу повторити три фрази. Записи не зберігатиму. "
    "Для згоди скажи «Так, погоджуюся». "
    "Дозволяєш зберегти зашифрований шаблон голосу на цьому пристрої?"
)


class Cancelled(Exception):
    """The setup was declined or the next piece of evidence was unusable."""


def installed() -> bool:
    """Check for both files without loading a model or opening another device."""
    try:
        from robot_agent.speaker import WEIGHTS

        return all(path.is_file() for path, _ in WEIGHTS)
    except (ImportError, OSError):
        return False


def confirms(phrase: str, code: str) -> bool:
    """Accept only the requested digits, written as numbers or spoken singly."""
    words = " ".join(UKRAINIAN_DIGITS[int(digit)] for digit in code)
    phrase = phrase.removeprefix("так ")
    return any(
        phrase == f"{CODE_PREFIX} {form}" for form in (code, " ".join(code), words)
    )


def _repeated(text: str, phrase: str) -> bool:
    """Tolerate small transcription differences but reject unrelated replies."""
    heard = set(re.findall(r"\w+", text.casefold()))
    expected = set(re.findall(r"\w{4,}", phrase.casefold()))
    return "?" not in text and len(heard & expected) * 2 >= len(expected)


def setup_reply(text: str) -> bool:
    """Keep a delayed phrase or confirmation out of the next chat turn."""
    if CODE_REPLY.search(text.casefold()):
        return True
    return any(_repeated(text, phrase) for phrase in PHRASES)


@dataclass
class Enrollment:
    voice: "DuplexVoice"
    verify: Callable[[], None]
    confirm_seconds: int
    on_reply: Callable[[str], str] | None = None

    def check(self) -> None:
        self.verify()
        capture = self.voice.capture
        if capture.cancelled() or capture.doubtful or not capture.clips.empty():
            raise Interrupted

    def _ask(
        self, prompt: str, seconds: int, *, short: bool = False
    ) -> tuple[str, bytes]:
        self.check()
        self.voice.speak(prompt)
        after = monotonic()
        with self.voice.capture.short_reply(after) if short else nullcontext():
            text = self.voice.listen_for_check(seconds).strip()
        pcm = self.voice.take_sample()
        self.check()
        if (
            not pcm
            or not text
            or self.voice.capture.received < after
            or self.voice.capture.received - after > seconds
        ):
            raise Cancelled
        if self.on_reply:
            self.on_reply(text)
        return text, pcm

    def consents(self) -> bool:
        from robot_agent import onboarding

        text, _ = self._ask(_CONSENT, self.confirm_seconds, short=True)
        return onboarding.confirms(text)

    def collect(self, model: "SpeakerModel") -> "Vector":
        from robot_agent.speaker import reference

        samples = []
        for phrase in PHRASES:
            text, pcm = self._ask(f"Повтори за мною. {phrase}", SAMPLE_SECONDS)
            if _CANCEL.search(text) or not _repeated(text, phrase):
                raise Cancelled
            samples.append(model.sample(pcm))
            del pcm
            self.check()
        return reference(samples)

    def confirm(self, model: "SpeakerModel", vector: "Vector", code: str) -> None:
        from robot_agent.speaker import matches
        from robot_agent.voice_tools import normalize

        prompt = f"Щоб зберегти голос, скажи «Підтверджую код {code}»."
        text, pcm = self._ask(prompt, self.confirm_seconds)
        phrase = " ".join(normalize(text).replace(",", " ").split())
        if "?" in text or not confirms(phrase, code):
            raise Cancelled
        if not matches(vector, model.sample(pcm)):
            raise Cancelled
        self.check()
