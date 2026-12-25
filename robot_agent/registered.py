"""One locally verified hands-free encounter per wake, with no default user."""

import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING

from robot_agent import onboarding
from robot_agent.camera import PreviewError
from robot_agent.commands import CONFIRM_SECONDS, Conversation
from robot_agent.face_watch import FaceWatch
from robot_agent.greeting import greeting
from robot_agent.identity import UserProfile, find_profile
from robot_agent.interrupt import Interrupted
from robot_agent.spoken import STANDBY
from robot_agent.storage import ConversationStore, StorageError
from robot_agent.voice import SpeechTooLong, TranscriptionError
from robot_agent.voice_loop import (
    MAX_TRANSCRIPTION_FAILURES,
    VoiceLoop,
    wake_prompt,
    wake_request,
)
from robot_agent.voice_tools import shortcut

if TYPE_CHECKING:
    from robot_agent.duplex import DuplexVoice

REFUSAL = "Без підтвердження особи я не можу продовжити розмову."
_GRACE = 3.0
_RECHECK = 0.2
References = list[tuple[str, str, bytes]]


def _known(rows: References):
    try:
        from robot_agent.face_store import FaceVault
    except ImportError as exc:
        raise PreviewError("Install requirements-camera.txt.") from exc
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

    def check(self) -> None:
        """Check the binding again inside each transaction before commit."""
        if self.store.face_references() != self.rows:
            raise PreviewError("Face references changed.")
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


@dataclass
class RegisteredVoice:
    voice: "DuplexVoice"
    store: ConversationStore
    open_dialog: Callable[[UserProfile], Conversation]
    camera_index: int
    usage_untrusted: bool = False

    def run(self, aliases: str, idle: int) -> None:
        failures = 0
        while True:
            try:
                text = self.voice.listen(None, wake_prompt(aliases))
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
                continue
            cmd = shortcut(request)
            if cmd and cmd.name == "stop_speech":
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
                self.voice.discard()
                if self._start(access, request, aliases, idle):
                    return True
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

    def _start(self, access: _Access, request: str, aliases: str, idle: int) -> bool:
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
        dialog.chat.usage_untrusted = self.usage_untrusted
        loop = VoiceLoop(self.voice, dialog, lambda _: None)
        loop.aliases = aliases
        loop.verify = access.check
        loop.pending = request or None
        welcome = greeting(self.store, profile, request=request)
        try:
            self._active(access, loop, welcome, idle)
        finally:
            # A failed usage write must block paid calls until process restart.
            self.usage_untrusted = dialog.chat.usage_untrusted
        return dialog.done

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
