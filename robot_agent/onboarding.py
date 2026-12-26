"""Enroll one stable face after the person supplies a name."""
# Ukrainian consent, names and stop words.
# ruff: noqa: RUF001

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from robot_agent.camera import PreviewError
from robot_agent.faces import MIN_SCORE, PIPELINE, Vector, reference, similarity
from robot_agent.identity import InvalidDisplayName, UserProfile, validate_name
from robot_agent.storage import ConversationStore
from robot_agent.voice import SpeechTooLong, TranscriptionError

_EXPLANATION = (
    "Щоб упізнавати тебе, я можу зберегти на цьому пристрої твоє ім'я "
    "і зашифрований шаблон обличчя. Відповідай після короткої паузи. "
)
_CONSENT = "Погоджуєшся створити профіль?"
_NOTICE = "Збережу на пристрої твоє ім'я й зашифрований шаблон обличчя. "
_NAME = "Як тебе називати? Скажи лише ім'я."
_RETRY_CHOICE = "Після паузи скажи «Так, погоджуюся» або «Стоп, стоп, стоп»."
_RETRY_NAME = "Повтори, будь ласка, через пів секунди після запитання."
_NOT_NAME = re.compile(
    r"привіт|добре|окей|дякую|слухаю|повтори|зачекай|робот|robot|hello|ok|okay",
    re.IGNORECASE,
)
INTERRUPTED = "Реєстрацію перервано. Поклич мене ще раз і дочекайся кінця запитання."
_DECLINED = "Enrollment not confirmed."
_NAME_PREFIX = re.compile(r"^(?:мене звати|я|my name is)\s+", re.IGNORECASE)
_CANCEL = re.compile(
    r"\b(?:ні|не|стоп|скасуй|скасувати|стій|зупинись|зупинися|замовкни|"
    r"досить|відміна|відпочивай|засинай|no|not|stop|cancel|sleep|exit|quit)\b",
    re.IGNORECASE,
)
_YES = re.compile(
    r"(?:так|yes|(?:так[, ]+)?(?:я )?(?:погоджуюс[яь]|згоден|згодна|підтверджую))"
    r"[.!]?",
    re.IGNORECASE,
)


class EnrollmentStopped(PreviewError):
    """A fixed, speakable explanation for the person at the camera."""


def declined(answer: str) -> bool:
    return bool(_CANCEL.search(answer))


def confirms(answer: str) -> bool:
    return bool(_YES.fullmatch(answer.strip()))


def key_directory() -> Path:
    return Path.home() / ".robot-agent"


def checked_reference(vault, samples: list[Vector], rows) -> Vector:
    """Apply the same duplicate checks to trusted CLI and voice enrollment."""
    vector = reference(samples)
    for row in rows:
        existing = vault.open(*row)
        if max(similarity(v, existing) for v in [*samples, vector]) >= MIN_SCORE:
            raise PreviewError("Possible duplicate face. Check existing profiles.")
    return vector


def preferred_name(answer: str) -> str:
    raw = _NAME_PREFIX.sub("", answer.strip()).rstrip(".!")
    try:
        name = validate_name(raw)
    except InvalidDisplayName as exc:
        raise PreviewError(_DECLINED) from exc
    parts = re.split(r"[-'\u2019\u02bc]", name)
    valid = all(word.isalpha() for word in parts)
    if (
        not valid
        or declined(name)
        or confirms(name)
        or _NOT_NAME.fullmatch(name)
    ):
        raise PreviewError(_DECLINED)
    return name


def _question(
    ask: Callable[[str], str], prompt: str, *, intro: str = "", name: bool = False
) -> str:
    """Retry only this step, never a refusal or an interrupted encounter."""
    retry = f"{_RETRY_NAME if name else _RETRY_CHOICE} {prompt}"
    for question in (intro + prompt, retry):
        try:
            answer = ask(question).strip()
        except (SpeechTooLong, TranscriptionError):
            continue
        if declined(answer):
            raise EnrollmentStopped("Добре, профіль не створюю.")
        if name:
            try:
                return preferred_name(answer)
            except PreviewError:
                continue
        if confirms(answer):
            return answer
    raise EnrollmentStopped(
        "Не вдалося розібрати відповідь. Профіль не створено. Поклич мене ще раз."
    )


@dataclass(frozen=True)
class FaceQuestions:
    ask: Callable[[str], str]
    confirmations: bool

    def name(self, guard: Callable[[], None]) -> str:
        def guarded_ask(prompt: str) -> str:
            guard()
            try:
                return self.ask(prompt)
            finally:
                guard()

        if self.confirmations:
            _question(guarded_ask, _CONSENT, intro=_EXPLANATION)
        intro = "" if self.confirmations else _NOTICE
        name = _question(guarded_ask, _NAME, intro=intro, name=True)
        if self.confirmations:
            _question(guarded_ask, f"Запам'ятати тебе під іменем {name}?")
        return name


def enroll_by_voice(
    store: ConversationStore,
    watch,
    questions: FaceQuestions,
    *,
    expected: list[tuple[str, str, bytes]],
    cancelled: Callable[[], bool] | None = None,
) -> UserProfile:
    """Create a new ID only. Linking an existing account requires the local CLI."""
    from robot_agent.face_store import FaceVault

    def guard() -> None:
        if watch.owner is not None or not watch.valid():
            raise PreviewError("Enrollment interrupted.")
        if cancelled and cancelled():
            raise EnrollmentStopped(INTERRUPTED)

    name = questions.name(guard)
    samples = watch.samples()
    guard()
    vault = FaceVault(key_directory(), create=not expected)
    vector = checked_reference(vault, samples, expected)

    def seal(owner: str) -> bytes:
        guard()
        payload = vault.seal(owner, vector)
        guard()
        return payload

    user_id = store.enroll_face(
        user_id=None,
        display_name=name,
        pipeline=PIPELINE,
        seal=seal,
        expected=expected,
    )
    return UserProfile(user_id, name)
