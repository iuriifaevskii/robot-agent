"""One primary recognizer per consented encounter, with a local fallback."""

import time
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Event
from typing import TYPE_CHECKING

from robot_agent import background, onboarding
from robot_agent.cloud_stt import CloudSTT, Result
from robot_agent.commands import CONFIRM_SECONDS
from robot_agent.interrupt import Interrupted
from robot_agent.voice import SpeechTooLong, TranscriptionError
from robot_agent.voice_tools import normalize

if TYPE_CHECKING:
    from robot_agent.duplex import DuplexVoice

_DESTINATIONS = {"openai": "Опен Ей Ай", "elevenlabs": "Ілевен Лабс"}
_TIMEOUT = Result("", "STT timeout, using local recognition.", fallback=True)
_LONG_YES = "так дозволяю хмарне розпізнавання"


def _confirmed(text: str) -> bool:
    return onboarding.confirms(text) or (
        "?" not in text and normalize(text).replace(",", "") == _LONG_YES
    )


@dataclass
class SpeechSession:
    """At most one outstanding request, including after a timeout or user change."""

    client: CloudSTT
    voice: "DuplexVoice"
    busy: Event = field(default_factory=Event, init=False, repr=False)

    def notice(self, *, new: bool) -> str:
        name = _DESTINATIONS[self.client.provider]
        clips = "Ім'я й репліки" if new else "Репліки й команди"
        return (
            f"{clips} розпізнає {name}. Сервіс може зберігати записи. "
            "Для вимкнення скажи «Тільки локально»."
        )

    def consent(self, verify: Callable[[], None], check_voice) -> bool:
        """Only a fresh, locally confirmed answer can enable uploads."""
        name = _DESTINATIONS[self.client.provider]
        try:
            self.voice.speak(
                f"Дозволяєш надсилати до {name} аудіо твоїх реплік, "
                "зокрема команд та імені під час реєстрації? "
                "Сервіс може зберігати записи. Дозвіл діє до кінця розмови. "
                "Для згоди скажи «Так, я згоден» чи «Так, я згодна»."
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
                or capture.received - after > CONFIRM_SECONDS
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

    def recognize(
        self, pcm: bytes, verify: Callable[[], None], prompt: str = ""
    ) -> str:
        """Send once after local checks. Only a technical failure uses Whisper."""
        capture = self.voice.capture

        def check():
            verify()
            if capture.cancelled():
                raise Interrupted

        check()
        result = self._remote(pcm)
        check()
        self.voice.report(result.diagnostic)
        if result.fallback:
            text = self.voice.engine.transcribe_pcm(pcm, prompt)
            check()
            return text
        return result.text

    def _remote(self, pcm: bytes) -> Result:
        if self.busy.is_set():
            return Result("", "STT busy, using local recognition.", fallback=True)
        capture = self.voice.capture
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
            return self._wait(work, expires)
        finally:
            stopped.set()

    def _wait(self, work: Future, expires: float) -> Result:
        while True:
            if self.voice.capture.cancelled():
                raise Interrupted
            remaining = expires - time.monotonic()
            if remaining <= 0:
                return _TIMEOUT
            try:
                return work.result(timeout=min(remaining, 0.02))
            except TimeoutError:
                if work.done():
                    return _TIMEOUT
