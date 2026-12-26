"""One locally verified hands-free encounter per wake, with no default user."""

import time
from collections.abc import Callable
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field
from functools import partial
from importlib import import_module
from secrets import randbelow
from typing import TYPE_CHECKING

from robot_agent import camera, faces, onboarding, speaker_enrollment
from robot_agent.camera import PreviewError
from robot_agent.commands import CONFIRM_SECONDS, Conversation
from robot_agent.eyes import Eye
from robot_agent.face_watch import FaceWatch
from robot_agent.greeting import greeting
from robot_agent.identity import UserProfile, find_profile
from robot_agent.interrupt import Interrupted
from robot_agent.neck import Link, Neck
from robot_agent.objects_runtime import ObjectReader
from robot_agent.speaker_enrollment import CODE_REPLY, Enrollment, confirms
from robot_agent.speech_session import SpeechSession
from robot_agent.spoken import STANDBY, STT_FAILED, approves
from robot_agent.storage import ConversationStore, StorageError
from robot_agent.voice import SpeechTooLong, TranscriptionError
from robot_agent.voice_loop import (
    MAX_TRANSCRIPTION_FAILURES,
    VoiceLoop,
    local_only,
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
    local_only: bool = False
    speaker: tuple[str, bytes] | None = field(init=False, repr=False, default=None)
    pending: tuple[str, bytes] | None = field(init=False, repr=False, default=None)
    owner: str | None = field(init=False, repr=False)

    def __post_init__(self):
        self.owner = self.watch.owner
        if self.owner is not None:
            self.speaker = self.store.speaker_reference(self.owner)

    def check(self) -> None:
        """Check the binding again inside each transaction before commit."""
        if self.watch.owner != self.owner or self.store.face_references() != self.rows:
            raise PreviewError("Face references changed.")
        if self.owner is not None:
            actual = self.store.speaker_reference(self.owner)
            inserting = self.pending is not None and actual == self.pending
            if actual != self.speaker and not inserting:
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
        self.owner = owner
        self.rows = rows

    def add_speaker(self, record: tuple[str, bytes], check: Callable[[], None]) -> None:
        """Permit only this insert during the transaction's final access check."""
        check()
        if self.owner is None or self.speaker is not None:
            raise Interrupted
        face = next(row for row in self.rows if row[0] == self.owner)
        previous = self.store.check_access
        self.pending = record
        self.store.check_access = check
        try:
            self.store.enroll_speaker(self.owner, face, *record)
            self.speaker = record
        finally:
            self.store.check_access = previous
            self.pending = None

    def poll(self) -> None:
        # Only the main thread polls SQLite, including during long replies.
        if time.monotonic() >= self.next_check:
            self.check()


class _VoiceRejected(PreviewError):
    """No speaker evidence can authorize this turn."""


class _Stop(Exception):
    """A local stop, regardless of who is speaking."""


def _check_stop(aliases: str, text: str) -> None:
    """A stop takes priority over a pending prompt or speaker check."""
    command = shortcut(wake_request(text, aliases) or text)
    if command and command.name == "stop_speech":
        raise _Stop


def _stop_turn(loop: VoiceLoop) -> None:
    """Hold motion and drop pending actions without ending the encounter."""
    if loop.dialog.neck:
        loop.dialog.neck.stop()
    loop.pending = None
    loop.reading_prompt = False
    loop.dialog.verbs = ""
    loop.dialog.object_followup = None


@dataclass
class _SpeakerCheck:
    voice: "DuplexVoice"
    access: _Access
    model: "SpeakerModel"
    enrolled: tuple[float, ...] = field(repr=False)
    aliases: str
    code: str = field(default="", init=False, repr=False)
    verbs: str = field(default="", init=False, repr=False)

    def attach(self, loop: VoiceLoop) -> None:
        loop.listen_request = None
        loop.listen = self.listen
        loop.dialog.ask = partial(self.ask, loop)
        loop.dialog.offer_voice_enrollment = False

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

    def verify(self, pcm: bytes | None) -> None:
        from robot_agent.speaker import matches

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

    def before_upload(self, pcm: bytes) -> None:
        """Even a person with insufficient voice evidence can stop playback."""
        try:
            self.verify(pcm)
        except _VoiceRejected:
            text = self.voice.private_transcribe(pcm)
            _check_stop(self.aliases, text)
            raise

    def checked_request(
        self, text: str, pcm: bytes | None, *, verified: bool = False
    ) -> str:
        """Repeated wake words never become a request or an approval."""
        while (tail := wake_request(text, self.aliases)) is not None:
            text = tail
        command = shortcut(text)
        if command and command.name == "stop_speech":
            raise _Stop
        phrase = " ".join(normalize(text).replace(",", " ").split())
        if phrase in {"", "так", "yes"}:
            raise _VoiceRejected
        if not verified:
            self.verify(pcm)
        if CODE_REPLY.search(phrase):
            if self.code and "?" not in text and confirms(phrase, self.code):
                return "так"
            raise _VoiceRejected
        if self.code and approves(text, self.verbs):
            raise _VoiceRejected
        return text

    def listen(self, timeout, prompt="") -> str:
        text = self.voice.listen_for_check(timeout, prompt)
        pcm = self.voice.take_sample()
        return self.checked_request(text, pcm) if text else ""

    def first_request(self, session: SpeechSession) -> str:
        """Match the first complete request before sending it or reading a profile."""
        self.voice.discard()
        self.voice.speak(f"{session.notice(new=False)} {_ASK_LONGER}")
        after = time.monotonic()
        verified = False

        def recognize(pcm):
            nonlocal verified
            if not 0 <= self.voice.capture.received - after <= CONFIRM_SECONDS:
                raise _VoiceRejected
            self.before_upload(pcm)
            text = session.recognize(pcm, self.access.check)
            verified = bool(text)
            return text

        text = self.voice.listen(CONFIRM_SECONDS, recognize=recognize)
        if not text or speaker_enrollment.setup_reply(text):
            raise _VoiceRejected
        return self.checked_request(text, None, verified=verified)

    def activate(self, request: str, session: SpeechSession | None = None) -> str:
        if request:
            request = self.checked_request(request, self.voice.take_sample())
        elif session:
            request = self.first_request(session)
        else:
            # The wake word alone is never enough to read the profile.
            self.voice.discard()
            self.voice.speak(_ASK_LONGER)
            after = time.monotonic()
            text = self.voice.listen_for_check(CONFIRM_SECONDS)
            if (
                not text
                or self.voice.capture.received < after
                or self.voice.capture.received - after > CONFIRM_SECONDS
            ):
                raise _VoiceRejected
            request = self.checked_request(text, self.voice.take_sample())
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
    camera_backend: str = field(default="opencv", kw_only=True)
    confirmations: bool = field(default=False, kw_only=True)
    speaker_verification: bool = field(default=True, kw_only=True)
    object_recognition: bool = field(default=True, kw_only=True)
    neck_link: Link | None = field(default=None, kw_only=True, repr=False)
    speech: SpeechSession | None = field(default=None, kw_only=True)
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
            capture = self.voice.capture
            if request is None or capture.gate.may_be_echo(capture.received):
                self.voice.take_sample()
                continue
            cmd = shortcut(request)
            if cmd and cmd.name == "stop_speech":
                self.voice.take_sample()
                continue
            self.voice.eyes(Eye.PROCESSING)
            if self.encounter(request, aliases, idle):
                return

    def encounter(self, request: str, aliases: str, idle: int) -> bool:
        """Return true only for a verified exit. Never log a transcript."""
        notice = STANDBY
        try:
            rows = self.store.face_references()
            with FaceWatch(
                self.camera_index, _known(rows), backend=self.camera_backend
            ) as watch:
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
        except onboarding.EnrollmentStopped as exc:
            notice = str(exc)
        except (SpeechTooLong, TranscriptionError):
            notice = STT_FAILED
        except (PreviewError, StorageError, Interrupted):
            notice = REFUSAL
        finally:
            self.store.check_access = None
            self.voice.capture.permitted = self.voice.capture.poll_access = None
            self.voice.discard()
        if notice != STANDBY:
            self.voice.eyes(Eye.ERROR)
        with suppress(Interrupted):
            self.voice.speak(notice)
        return False

    def _ask(
        self,
        question: str,
        *,
        recognize: Callable[[float, bytes], str] | None = None,
    ) -> str:
        self.voice.speak(question)
        after = time.monotonic()
        capture = self.voice.capture
        try:
            with capture.short_reply(after):
                capture.gate.wait_for_tail()
                self.voice.report("Face setup: listening.")
                if recognize:
                    reply = self.voice.listen_once(
                        CONFIRM_SECONDS, recognize=partial(recognize, after)
                    )
                else:
                    reply = self.voice.listen_once(CONFIRM_SECONDS)
        except TranscriptionError:
            self.voice.report("Face setup: transcription failed.")
            raise
        except SpeechTooLong:
            self.voice.report("Face setup: reply too long.")
            raise
        if reply is None:
            self.voice.report("Face setup: no speech detected.")
            return ""
        answer, doubtful = reply
        return self._face_reply(answer, doubtful, after)

    def _face_reply(self, answer: str, doubtful: bool, after: float) -> str:
        capture = self.voice.capture
        # An isolated stop can only cancel. Never interpret other words
        # from a stale or echo-prone clip as the person's decision.
        if answer.casefold().strip(" .!,?") in {"ні", "стоп", "no", "stop"}:
            return answer
        if capture.received < after:
            self.voice.report("Face setup: speech started before the prompt ended.")
            return ""
        if doubtful or capture.gate.may_be_echo(capture.received):
            self.voice.report("Face setup: possible speaker echo.")
            return ""
        if capture.received - after > CONFIRM_SECONDS:
            self.voice.report("Face setup: reply timed out.")
            return ""
        if not answer:
            self.voice.report("Face setup: no words recognized.")
        return answer

    def _speaker_model(self) -> "SpeakerModel":
        from robot_agent.speaker import SpeakerModel

        if self._model is None:
            self._model = SpeakerModel()
        return self._model

    def _speaker(self, access: _Access, aliases: str) -> _SpeakerCheck | None:
        if access.speaker is None:
            return None
        if not self.speaker_verification:
            self.voice.report("This profile requires AGENT_SPEAKER_VERIFICATION=1.")
            raise _VoiceRejected
        try:
            from robot_agent.speaker import PIPELINE
            from robot_agent.speaker_store import SpeakerVault

            pipeline, payload = access.speaker
            if pipeline != PIPELINE:
                raise _VoiceRejected
            vault = SpeakerVault(onboarding.key_directory())
            vector = vault.open(access.watch.owner, pipeline, payload)
            model = self._speaker_model()
        except (ImportError, OSError, PreviewError):
            self.voice.report("Check the local speaker installation and reference.")
            raise _VoiceRejected from None
        return _SpeakerCheck(self.voice, access, model, vector, aliases)

    def _enroll_voice(self, access: _Access, loop: VoiceLoop) -> str:
        if access.speaker is not None:
            return "Твій голос уже зареєстровано."
        if not self.speaker_verification or not speaker_enrollment.installed():
            return "Перевірка голосу недоступна. Перевір налаштування."
        if access.owner is None or access.owner != loop.dialog.chat.user_id:
            raise Interrupted
        return self._voice_setup(access, loop)

    def _voice_setup(self, access: _Access, loop: VoiceLoop) -> str:
        # Voice templates, challenges and their approvals always use local audio.
        setup = Enrollment(
            self.voice, access.check, CONFIRM_SECONDS, on_reply=loop._handle_opt_out
        )
        completed = False
        try:
            if self.confirmations:
                if not setup.consents():
                    completed = True
                    return "Добре, голос не зберігаю. Можемо далі розмовляти."
            else:
                self.voice.speak(
                    "Збережу зашифрований шаблон голосу на цьому пристрої. "
                    "Для перевірки повтори три фрази й код."
                )
            loop.after_enrollment = True
            cloud_enabled = loop.listen_request is not None
            self._record_voice(access, loop, setup)
            if cloud_enabled:
                self._enable_cloud(access, loop)
            completed = True
        except (speaker_enrollment.Cancelled, SpeechTooLong, TranscriptionError):
            return "Голос не збережено. Можеш попросити мене ще раз."
        except (ImportError, OSError, PreviewError, StorageError):
            # A changed identity or reference must still end this encounter.
            access.check()
            return "Голос зберегти не вдалося. Перевір локальні налаштування."
        finally:
            self.voice.discard()
            if not completed:
                # A late phrase or approval can still arrive after a timeout.
                loop.listen_request = None
        self.voice.eyes(Eye.HAPPY)
        return "Голос збережено. Тепер я перевірятиму його під час розмови."

    def _record_voice(
        self, access: _Access, loop: VoiceLoop, setup: Enrollment
    ) -> None:
        from robot_agent.speaker import PIPELINE, UnclearSpeech
        from robot_agent.speaker_store import SpeakerVault

        vault = SpeakerVault(onboarding.key_directory())
        model = self._speaker_model()
        try:
            vector = setup.collect(model)
            setup.confirm(model, vector, f"{randbelow(1000):03d}")
        except UnclearSpeech:
            raise speaker_enrollment.Cancelled from None
        owner = loop.dialog.chat.user_id
        if owner != access.owner:
            raise Interrupted
        payload = vault.seal(owner, PIPELINE, vector)
        speaker = _SpeakerCheck(self.voice, access, model, vector, loop.aliases)
        access.add_speaker((PIPELINE, payload), setup.check)
        speaker.attach(loop)

    def _face_questions(
        self, access: _Access, aliases: str, session: SpeechSession
    ) -> Callable[[str], str]:
        def recognize(after: float, pcm: bytes) -> str:
            # Reject an early or late clip before the network sees it.
            if not 0 <= self.voice.capture.received - after <= CONFIRM_SECONDS:
                return ""
            return session.recognize(pcm, access.check)

        notice = "" if self.confirmations else session.notice(new=True)

        def ask(question: str) -> str:
            nonlocal notice
            if access.local_only:
                return self._ask(question)
            if notice:
                question, notice = f"{notice} {question}", ""
            answer = self._ask(question, recognize=recognize)
            if not local_only(answer, aliases):
                return answer
            if self.confirmations:
                raise onboarding.EnrollmentStopped(
                    "Хмарне розпізнавання вимкнено. Профіль не створено."
                )
            access.local_only = True
            self.voice.speak("Хмарне розпізнавання вимкнено.")
            return ""

        return ask

    def _enroll_face(
        self, access: _Access, aliases: str, session: SpeechSession | None
    ) -> UserProfile:
        ask = self._face_questions(access, aliases, session) if session else self._ask
        # Enrollment changes the snapshot. Check presence until its commit.
        self.store.check_access = access.require_face
        try:
            return onboarding.enroll_by_voice(
                self.store,
                access.watch,
                onboarding.FaceQuestions(ask, self.confirmations),
                expected=access.rows,
                cancelled=self.voice.capture.cancelled,
            )
        except (PreviewError, Interrupted) as exc:
            if not access.watch.valid():
                raise onboarding.EnrollmentStopped(
                    "Мені треба чітко бачити твоє обличчя. Залишся в кадрі наодинці "
                    "й поклич мене ще раз."
                ) from None
            if isinstance(exc, Interrupted):
                raise onboarding.EnrollmentStopped(onboarding.INTERRUPTED) from None
            raise

    def _start(self, access: _Access, request: str, aliases: str, idle: int) -> bool:
        speaker = self._speaker(access, aliases)
        initial = (
            self.speech if speaker and not request and not self.confirmations else None
        )
        if speaker:
            request = speaker.activate(request, initial)
        self.voice.discard()
        owner = access.watch.owner
        access.local_only = local_only(request, aliases)
        if access.local_only:
            request = ""
            self.voice.speak("Розпізнаватиму мовлення на цьому пристрої.")
        cloud = owner is None and self._use_provider(access, None)
        if owner is None:
            profile = self._enroll_face(access, aliases, self.speech if cloud else None)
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
        dialog.confirmations = self.confirmations
        dialog.chat.usage_untrusted = self.usage_untrusted
        loop = VoiceLoop(self.voice, dialog, lambda _: None)
        loop.aliases = aliases
        loop.verify = access.check
        dialog.enroll_voice = partial(self._enroll_voice, access, loop)
        if speaker:
            speaker.attach(loop)
        else:
            dialog.offer_voice_enrollment = (
                self.speaker_verification and speaker_enrollment.installed()
            )
        if (cloud or initial) and not access.local_only:
            self._enable_cloud(access, loop)
        loop.pending = request or None
        welcome = greeting(self.store, profile, request=request)
        self.voice.eyes(Eye.HAPPY)
        self._run_dialog(access, loop, welcome, idle, new=owner is None)
        return dialog.done

    def _run_dialog(
        self, access: _Access, loop: VoiceLoop, welcome: str, idle: int, *, new: bool
    ) -> None:
        dialog = loop.dialog
        with self._neck(access) as neck:
            try:
                dialog.neck = neck
                if neck:
                    self.voice.check_stop = partial(_check_stop, loop.aliases)
                if self.object_recognition and self._objects.available():
                    dialog.look = partial(self._look, access, neck)
                self._active(access, loop, welcome, idle, new=new)
            finally:
                self.voice.check_stop = None
                loop.listen_request = None
                dialog.neck = dialog.look = None
                dialog.enroll_voice = None
                dialog.reset()
                # A failed usage write must block paid calls until process restart.
                self.usage_untrusted = dialog.chat.usage_untrusted

    def _neck(self, access: _Access):
        if self.neck_link is None:
            return nullcontext()
        return Neck(self.neck_link, access.watch, self.voice.capture)

    def _look(self, access: _Access, neck: Neck | None, held: bool) -> "Observation":
        access.check()

        def check_active():
            # Right after the cue a short stop may still be classified as
            # possible echo. Yield to the listener without consuming that clip.
            capture = self.voice.capture
            if capture.cancelled() or capture.doubtful or not capture.clips.empty():
                raise Interrupted

        def cue():
            self.voice.speak("Повільно посунь руку разом із предметом.")

        with neck.still() if neck else nullcontext():
            result = self._objects.ask(access.watch, held, check_active, cue)
            if neck and held and result.target:
                check_active()
                access.check()
                neck.glance(self._objects, result)
            return result

    def _use_provider(self, access: _Access, speaker: _SpeakerCheck | None) -> bool:
        session = self.speech
        capture = self.voice.capture
        if (
            session is None
            or access.local_only
            or capture.cancelled()
            or capture.doubtful
            or not capture.clips.empty()
            or self.voice.heard
        ):
            # A real interruption takes priority over the optional offer.
            return False
        if not self.confirmations:
            return True
        try:
            consent = session.consent(access.check, speaker.verify if speaker else None)
        except _VoiceRejected:
            # A short or unverified answer cannot enable cloud recognition.
            # The next request still needs its own local speaker check.
            consent = False
        if not consent:
            self.voice.report("STT local. Cloud recognition was not confirmed.")
            self.voice.speak("Розпізнаватиму мовлення на цьому пристрої.")
            return False
        self.voice.report(f"STT {session.client.provider} enabled for this encounter.")
        self.voice.speak("Добре. Щоб вимкнути, скажи «Тільки локально».")
        return True

    def _enable_cloud(self, access: _Access, loop: VoiceLoop) -> None:
        session = self.speech
        if session is None:
            return
        speaker = self._speaker(access, loop.aliases)
        interrupted = False

        def request(timeout, prompt):
            nonlocal interrupted
            if interrupted or loop.after_enrollment:
                # Keep the clip for the local speaker check, including a new
                # request that replaced an in-flight transcription.
                interrupted = False
                return loop.listen(timeout)
            verified = False

            def recognize(pcm):
                nonlocal verified
                if speaker:
                    speaker.before_upload(pcm)
                text = session.recognize(pcm, access.check, prompt)
                if speaker_enrollment.setup_reply(text):
                    return ""
                verified = bool(text)
                return text

            try:
                text = self.voice.listen(timeout, prompt, recognize=recognize)
            except Interrupted:
                interrupted = self.voice.capture.active.is_set()
                raise
            if speaker and text:
                return speaker.checked_request(text, None, verified=verified)
            return text

        loop.listen_request = request

    def _announce(self, access: _Access, loop: VoiceLoop, welcome: str) -> None:
        if self.speech and self._use_provider(access, None):
            notice = self.speech.notice(new=False)
            self.voice.speak(f"{welcome} {notice}".strip())
            access.check()
            self._enable_cloud(access, loop)
        elif welcome:
            self.voice.speak(welcome)

    def _active(
        self, access: _Access, loop: VoiceLoop, welcome: str, idle: int, *, new: bool
    ) -> None:
        offer = self.confirmations and new and loop.dialog.offer_voice_enrollment
        ask_cloud = (
            not new
            and self.speech is not None
            and not access.local_only
            and loop.listen_request is None
        )
        while not (loop.dialog.sleeping or loop.dialog.done):
            try:
                access.check()
                if ask_cloud and not self.confirmations:
                    ask_cloud = False
                    message, welcome = welcome, ""
                    self._announce(access, loop, message)
                elif welcome:
                    message, welcome = welcome, ""
                    self.voice.speak(message)
                elif offer:
                    offer = False
                    welcome = self._enroll_voice(access, loop)
                elif ask_cloud and not loop.pending:
                    ask_cloud = False
                    if self._use_provider(access, self._speaker(access, loop.aliases)):
                        self._enable_cloud(access, loop)
                else:
                    loop.step(idle)
            except _Stop:
                _stop_turn(loop)
            except Interrupted:
                if not access.watch.valid():
                    welcome = ""
                    loop.listen_request = None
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
