"""Optional second opinion for ordinary turns in one verified encounter."""

import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING

from robot_agent import background, onboarding
from robot_agent.cloud_stt import CloudSTT, Result
from robot_agent.commands import CONFIRM_SECONDS, prompt_reply
from robot_agent.interrupt import Interrupted
from robot_agent.speaker_enrollment import setup_reply
from robot_agent.voice import SpeechTooLong, TranscriptionError
from robot_agent.voice_loop import local_only, wake_request
from robot_agent.voice_tools import (
    enrollment_request,
    normalize,
    object_question,
    shortcut,
    showing_now,
)

if TYPE_CHECKING:
    from robot_agent.duplex import DuplexVoice

_DESTINATIONS = {"openai": "Опен Ей Ай", "elevenlabs": "Ілевен Лабс"}
_LONG_YES = "так дозволяю хмарне розпізнавання"


def _confirmed(text: str) -> bool:
    return onboarding.confirms(text) or (
        "?" not in text and normalize(text).replace(",", "") == _LONG_YES
    )


def _private(text: str, aliases: str) -> bool:
    """Never substitute a remote decision for an on-device control."""
    return (
        not text
        or wake_request(text, aliases) is not None
        or setup_reply(text)
        or prompt_reply(text)
        or _confirmed(text)
        or enrollment_request(text)
        or object_question(text) is not None
        or showing_now(text)
        or local_only(text, aliases)
        or text.lstrip().startswith("/")
        or bool(shortcut(text))
    )


@dataclass
class SpeechSession:
    """At most one outstanding request, including after a timeout or user change."""

    client: CloudSTT
    voice: "DuplexVoice"
    busy: Event = field(default_factory=Event, init=False, repr=False)

    def consent(self, verify: Callable[[], None], check_voice) -> bool:
        """Only a fresh, locally confirmed answer can enable uploads."""
        name = _DESTINATIONS[self.client.provider]
        try:
            self.voice.speak(
                f"Можу надсилати аудіо твоїх запитань до {name} для розпізнавання. "
                "Сервіс може зберігати записи. Дозволяєш на цю розмову? "
                "Для згоди скажи «Так, дозволяю хмарне розпізнавання»."
            )
            capture = self.voice.capture
            after = time.monotonic()
            with capture.short_reply(after):
                capture.gate.wait_for_tail()
                text = self.voice.listen_for_check(CONFIRM_SECONDS, single=True)
            pcm = self.voice.take_sample()
            verify()
            if (
                not pcm
                or capture.received < after
                or capture.gate.may_be_echo(capture.received)
                or time.monotonic() - after > CONFIRM_SECONDS
                or capture.cancelled()
                or not _confirmed(text)
            ):
                return False
            if check_voice:
                check_voice(pcm)
            verify()
            return not capture.cancelled()
        except (SpeechTooLong, TranscriptionError):
            return False
        finally:
            self.voice.discard()

    def recognize(self, text: str, pcm: bytes | None, aliases: str, verify) -> str:
        """Reuse one local command check as the fallback for this exact clip."""
        if not pcm or _private(text, aliases):
            return text
        if self.busy.is_set():
            self.voice.report("STT busy, using local recognition.")
            return text
        verify()
        capture = self.voice.capture
        if capture.cancelled():
            raise Interrupted
        active = capture.active
        stopped = Event()
        expires = time.monotonic() + self.client.timeout

        def allowed():
            return (
                not stopped.is_set()
                and not active.is_set()
                and not capture.failed.is_set()
                and not capture.blocked()
                and time.monotonic() < expires
            )

        try:
            work = background.start(lambda: self.client.transcribe(pcm, allowed))
            self.busy.set()
            work.add_done_callback(lambda _: self.busy.clear())
            result = self._wait(work, expires)
            verify()
            if capture.cancelled():
                raise Interrupted
        finally:
            stopped.set()
        self.voice.report(result.diagnostic)
        if not result.text or _private(result.text, aliases):
            return text
        return result.text

    def _wait(self, work: Future, expires: float) -> Result:
        while True:
            if self.voice.capture.cancelled():
                raise Interrupted
            remaining = expires - time.monotonic()
            if remaining <= 0:
                return Result("", "STT timeout, using local recognition.")
            try:
                return work.result(timeout=min(remaining, 0.02))
            except TimeoutError:
                if work.done():
                    return Result("", "STT timeout, using local recognition.")
