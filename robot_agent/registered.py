"""One locally verified hands-free encounter per wake, with no default user."""

import re
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
from secrets import randbelow
from typing import TYPE_CHECKING

from robot_agent import camera, faces, onboarding
from robot_agent.camera import PreviewError
from robot_agent.commands import CONFIRM_SECONDS, Conversation
from robot_agent.face_watch import FaceWatch
from robot_agent.greeting import greeting
from robot_agent.identity import UserProfile, find_profile
from robot_agent.interrupt import Interrupted
from robot_agent.objects_runtime import ObjectReader
from robot_agent.spoken import STANDBY, approves
from robot_agent.storage import ConversationStore, StorageError
from robot_agent.voice import UKRAINIAN_DIGITS, SpeechTooLong, TranscriptionError
from robot_agent.voice_loop import (
    MAX_TRANSCRIPTION_FAILURES,
    VoiceLoop,
    wake_prompt,
    wake_request,
)
from robot_agent.voice_tools import normalize, shortcut

if TYPE_CHECKING:
    from robot_agent.duplex import DuplexVoice
    from robot_agent.objects import Observation
    from robot_agent.speaker import SpeakerModel

REFUSAL = "Без підтвердження особи я не можу продовжити розмову."
_ASK_LONGER = "Слухаю. Скажи свій запит повним реченням."
_VOICE_REFUSAL = "Голос не підтверджено. Поклич мене ще раз."
_CODE_PREFIX = "підтверджую код"
# Catch delayed STT variants broadly. Only an exact answer can approve.
_CODE_REPLY = re.compile(r"\b" + _CODE_PREFIX.replace(" ", r"[\W_]+") + r"\b")
_GRACE = 3.0
_RECHECK = 0.2
References = list[tuple[str, str, bytes]]


def check_face_setup() -> None:
    """Fail before listening if the local face pipeline cannot run."""
    try:
        import_module("robot_agent.face_store")
        import_module("cv2")
    except (ImportError, OSError) as exc:
        raise PreviewError("Install requirements-camera.txt.") from exc
    # Check the same pinned files without allocating a second inference engine.
    camera.verify_model(camera._MODEL, camera._DIGEST, "YuNet")
    camera.verify_model(faces._MODEL, faces._DIGEST, "SFace")


def _known(rows: References):
    from robot_agent.face_store import FaceVault

    if not rows:
        return {}
    vault = FaceVault(onboarding.key_directory())
    return {row[0]: vault.open(*row) for row in rows}


@dataclass
class _Access:
    store: ConversationStore
    watch: FaceWatch
    rows: References
    next_check: float = 0.0
    speaker: tuple[str, bytes] | None = field(init=False, repr=False, default=None)

    def __post_init__(self):
        if self.watch.owner is not None:
            self.speaker = self.store.speaker_reference(self.watch.owner)

    def check(self) -> None:
        """Check the binding again inside each transaction before commit."""
        if self.store.face_references() != self.rows:
            raise PreviewError("Face references changed.")
        owner = self.watch.owner
        if owner is not None and self.store.speaker_reference(owner) != self.speaker:
            raise PreviewError("Voice reference changed.")
        self.require_face()
        self.next_check = time.monotonic() + _RECHECK

    def require_face(self) -> None:
        if not self.watch.valid():
            raise Interrupted

    def refresh(self, owner: str) -> None:
        rows = self.store.face_references()
        if [r for r in rows if r[0] != owner] != self.rows:
            raise PreviewError("Face references changed.")
        vector = _known(rows).get(owner)
        if vector is None:
            raise Interrupted
        self.watch.bind_enrolled(owner, vector)
        self.rows = rows

    def poll(self) -> None:
        # Only the main thread polls SQLite, including during long replies.
        if time.monotonic() >= self.next_check:
            self.check()


class _VoiceRejected(PreviewError):
    """No speaker evidence can authorize this turn."""


class _Stop(Exception):
    """A local stop, regardless of who is speaking."""


def _confirms(phrase: str, code: str) -> bool:
    """Accept only the requested digits, written as numbers or spoken singly."""
    words = " ".join(UKRAINIAN_DIGITS[int(digit)] for digit in code)
    phrase = phrase.removeprefix("так ")
    return any(
        phrase == f"{_CODE_PREFIX} {form}" for form in (code, " ".join(code), words)
    )


@dataclass
class _SpeakerCheck:
    voice: "DuplexVoice"
    access: _Access
    model: "SpeakerModel"
    enrolled: tuple[float, ...] = field(repr=False)
    aliases: str
    code: str = field(default="", init=False, repr=False)
    verbs: str = field(default="", init=False, repr=False)

    def ask(self, loop: VoiceLoop, question: str) -> str:
        """A recorded fixed approval must not authorize a later proposal."""
        if not loop.dialog.verbs:
            return loop.ask(question)
        self.verbs = loop.dialog.verbs
        self.code = f"{randbelow(1000):03d}"
        try:
            hint = f" Для згоди скажи «Підтверджую код {self.code}»."
            return loop.ask(question + hint)
        finally:
            self.code = self.verbs = ""

    def verify(self) -> None:
        from robot_agent.speaker import matches

        pcm = self.voice.take_sample()
        self.access.check()
        if pcm is None or self.voice.capture.cancelled():
            raise _VoiceRejected
        try:
            candidate = self.model.sample(pcm)
        except PreviewError:
            raise _VoiceRejected from None
        self.access.check()
        if self.voice.capture.cancelled() or not matches(self.enrolled, candidate):
            raise _VoiceRejected

    def checked_request(self, text: str) -> str:
        """Repeated wake words never become a request or an approval."""
        while (tail := wake_request(text, self.aliases)) is not None:
            text = tail
        command = shortcut(text)
        if command and command.name == "stop_speech":
            self.voice.take_sample()
            raise _Stop
        phrase = " ".join(normalize(text).replace(",", " ").split())
        if phrase in {"", "так", "yes"}:
            raise _VoiceRejected
        self.verify()
        if _CODE_REPLY.search(phrase):
            if self.code and "?" not in text and _confirms(phrase, self.code):
                return "так"
            raise _VoiceRejected
        if self.code and approves(text, self.verbs):
            raise _VoiceRejected
        return text

    def listen(self, timeout, prompt="") -> str:
        text = self.voice.listen_for_check(timeout, prompt)
        return self.checked_request(text) if text else ""

    def activate(self, request: str) -> str:
        if request:
            request = self.checked_request(request)
        else:
            # The wake word alone is never enough to read the profile.
            self.voice.discard()
            self.voice.speak(_ASK_LONGER)
            after = time.monotonic()
            text = self.voice.listen_for_check(CONFIRM_SECONDS)
            if (
                not text
                or self.voice.capture.received < after
                or time.monotonic() - after > CONFIRM_SECONDS
            ):
                raise _VoiceRejected
            request = self.checked_request(text)
        if normalize(request).replace(",", "") == "привіт давай поговоримо":
            return ""
        return request


@dataclass
class RegisteredVoice:
    voice: "DuplexVoice"
    store: ConversationStore
    open_dialog: Callable[[UserProfile], Conversation]
    camera_index: int
    usage_untrusted: bool = False
    speaker_verification: bool = field(default=True, kw_only=True)
    object_recognition: bool = field(default=True, kw_only=True)
    _model: "SpeakerModel | None" = field(init=False, default=None, repr=False)
    _objects: ObjectReader = field(init=False, default_factory=ObjectReader, repr=False)

    def run(self, aliases: str, idle: int) -> None:
        failures = 0
        while True:
            try:
                text = self.voice.listen_for_check(None, wake_prompt(aliases))
            except SpeechTooLong:
                continue
            except TranscriptionError:
                failures += 1
                if failures >= MAX_TRANSCRIPTION_FAILURES:
                    raise
                continue
            failures = 0
            request = wake_request(text, aliases)
            if request is None:
                self.voice.take_sample()
                continue
            cmd = shortcut(request)
            if cmd and cmd.name == "stop_speech":
                self.voice.take_sample()
                continue
            if self.encounter(request, aliases, idle):
                return

    def encounter(self, request: str, aliases: str, idle: int) -> bool:
        """Return true only for a verified exit. Never log a transcript."""
        notice = STANDBY
        try:
            rows = self.store.face_references()
            with FaceWatch(self.camera_index, _known(rows)) as watch:
                access = _Access(self.store, watch, rows)
                self.voice.capture.permitted = watch.valid
                self.voice.capture.poll_access = access.poll
                access.check()
                if self.voice.capture.cancelled():
                    raise Interrupted
                if self._start(access, request, aliases, idle):
                    return True
        except _Stop:
            return False
        except _VoiceRejected:
            notice = _VOICE_REFUSAL
        except (
            PreviewError,
            StorageError,
            Interrupted,
            SpeechTooLong,
            TranscriptionError,
        ):
            notice = REFUSAL
        finally:
            self.store.check_access = None
            self.voice.capture.permitted = self.voice.capture.poll_access = None
            self.voice.discard()
        with suppress(Interrupted):
            self.voice.speak(notice)
        return False

    def _ask(self, question: str) -> str:
        self.voice.speak(question)
        after = time.monotonic()
        answer = self.voice.listen(CONFIRM_SECONDS)
        if (
            self.voice.capture.received < after
            or time.monotonic() - after > CONFIRM_SECONDS
        ):
            raise Interrupted
        return answer

    def _speaker(self, access: _Access, aliases: str) -> _SpeakerCheck | None:
        if access.speaker is None:
            return None
        if not self.speaker_verification:
            self.voice.report("This profile requires AGENT_SPEAKER_VERIFICATION=1.")
            raise _VoiceRejected
        try:
            from robot_agent.speaker import PIPELINE, SpeakerModel
            from robot_agent.speaker_store import SpeakerVault

            pipeline, payload = access.speaker
            if pipeline != PIPELINE:
                raise _VoiceRejected
            vault = SpeakerVault(onboarding.key_directory())
            vector = vault.open(access.watch.owner, pipeline, payload)
            if self._model is None:
                self._model = SpeakerModel()
        except (ImportError, OSError, PreviewError):
            self.voice.report("Check the local speaker installation and reference.")
            raise _VoiceRejected from None
        return _SpeakerCheck(self.voice, access, self._model, vector, aliases)

    def _start(self, access: _Access, request: str, aliases: str, idle: int) -> bool:
        speaker = self._speaker(access, aliases)
        if speaker:
            request = speaker.activate(request)
        self.voice.discard()
        owner = access.watch.owner
        if owner is None:
            # Enrollment changes the snapshot. Check presence until its commit.
            self.store.check_access = access.require_face
            profile = onboarding.enroll_by_voice(
                self.store,
                access.watch,
                self._ask,
                expected=access.rows,
                cancelled=self.voice.capture.cancelled,
            )
            access.refresh(profile.user_id)
            request = ""
            self.voice.discard()
        else:
            profile = find_profile(self.store, owner)
            if profile is None:
                raise Interrupted
        access.check()
        self.store.check_access = access.check
        dialog = self.open_dialog(profile)
        dialog.registered = True
        if self.object_recognition and self._objects.available():
            dialog.look = partial(self._look, access)
        dialog.chat.usage_untrusted = self.usage_untrusted
        loop = VoiceLoop(self.voice, dialog, lambda _: None)
        loop.aliases = aliases
        loop.verify = access.check
        if speaker:
            loop.listen = speaker.listen
            dialog.ask = partial(speaker.ask, loop)
        loop.pending = request or None
        welcome = greeting(self.store, profile, request=request)
        try:
            self._active(access, loop, welcome, idle)
        finally:
            dialog.reset()
            # A failed usage write must block paid calls until process restart.
            self.usage_untrusted = dialog.chat.usage_untrusted
        return dialog.done

    def _look(self, access: _Access, held: bool) -> "Observation":
        access.check()

        def check_active():
            # Right after the cue a short stop may still be classified as
            # possible echo. Yield to the listener without consuming that clip.
            capture = self.voice.capture
            if capture.cancelled() or capture.doubtful or not capture.clips.empty():
                raise Interrupted

        def cue():
            self.voice.speak("Повільно посунь руку разом із предметом.")

        return self._objects.ask(access.watch, held, check_active, cue)

    def _active(
        self, access: _Access, loop: VoiceLoop, welcome: str, idle: int
    ) -> None:
        while not (loop.dialog.sleeping or loop.dialog.done):
            try:
                access.check()
                if welcome:
                    message, welcome = welcome, ""
                    self.voice.speak(message)
                else:
                    loop.step(idle)
            except _Stop:
                loop.pending = None
                loop.dialog.verbs = ""
                loop.dialog.object_followup = None
            except Interrupted:
                if not access.watch.valid():
                    welcome = ""
                    self._resume(access, loop)

    def _resume(self, access: _Access, loop: VoiceLoop) -> None:
        loop.pending = None
        loop.reading_prompt = False
        loop.dialog.reset()
        loop.dialog.verbs = ""
        self.voice.discard()
        if not access.watch.resume(_GRACE):
            raise Interrupted
        access.check()
        self.voice.discard()
