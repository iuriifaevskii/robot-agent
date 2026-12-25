"""Local, explicit enrollment for one stable face. No session or provider access."""

import re
from collections.abc import Callable
from pathlib import Path

from robot_agent.camera import PreviewError
from robot_agent.faces import MIN_SCORE, PIPELINE, Vector, reference, similarity
from robot_agent.identity import InvalidDisplayName, UserProfile, validate_name
from robot_agent.storage import ConversationStore

_CONSENT = (
    "Можу створити профіль і зберегти твоє ім'я та зашифрований шаблон "
    "обличчя на цьому пристрої, щоб упізнавати тебе. Ти погоджуєшся?"
)
_NAME = "Як тебе називати? Скажи лише ім'я."
_DECLINED = "Enrollment not confirmed."
_NAME_PREFIX = re.compile(r"^(?:мене звати|я|my name is)\s+", re.IGNORECASE)
_CONTROL = frozenset(
    (
        "ні не так стоп скасуй скасувати робот стій зупинись зупинися замовкни "
        "досить відміна відпочивай засинай no yes stop cancel robot sleep exit quit"
    ).split()
)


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
    if name.casefold() in _CONTROL or not all(word.isalpha() for word in parts):
        raise PreviewError(_DECLINED)
    return name


def _confirm(answer: str) -> None:
    if not re.fullmatch(r"(?:так|yes)[.!]?", answer.strip(), re.IGNORECASE):
        raise PreviewError(_DECLINED)


def enroll_by_voice(
    store: ConversationStore,
    watch,
    ask: Callable[[str], str],
    *,
    expected: list[tuple[str, str, bytes]],
    cancelled: Callable[[], bool] | None = None,
) -> UserProfile:
    """Create a new ID only. Linking an existing account requires the local CLI."""
    from robot_agent.face_store import FaceVault

    def guard() -> None:
        if watch.owner is not None or not watch.valid() or (cancelled and cancelled()):
            raise PreviewError("Enrollment interrupted.")

    def question(prompt: str) -> str:
        guard()
        answer = ask(prompt)
        guard()
        return answer

    _confirm(question(_CONSENT))
    name = preferred_name(question(_NAME))
    _confirm(question(f"Запам'ятати тебе під іменем {name}?"))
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
