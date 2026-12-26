"""One conversation controller for push-to-talk and hands-free turns."""

import re
import time
from collections.abc import Callable

from robot_agent.commands import CONFIRM_SECONDS, Conversation, prompt_reply
from robot_agent.eyes import Eye, ignore_eyes
from robot_agent.interrupt import Interrupted
from robot_agent.speaker_enrollment import setup_reply
from robot_agent.spoken import (
    LISTENING,
    LOCAL_ONLY,
    MANUAL_STANDBY,
    NOT_HEARD,
    STANDBY,
    TOO_LONG_CLIP,
    WAITING,
)
from robot_agent.voice import SpeechTooLong, TranscriptionError, VoiceError
from robot_agent.voice_tools import normalize, normalize_control, shortcut

DEFAULT_WAKE = "Robot,Робот,Робут,Роботе"
MAX_STOP_WORDS = 3
MAX_TRANSCRIPTION_FAILURES = 3
# Whisper may repeat its own prompt on noise. Never suggest executable commands.
COMMAND_PROMPT = "Розмова українською мовою."


def wake_request(text: str, aliases: str) -> str | None:
    """Return None for no address, an empty string for a wake-only call."""
    text = text.lstrip()
    for alias in aliases.split(","):
        if alias.strip():
            match = re.match(
                rf"^{re.escape(alias.strip())}(?:[\s,.!?:…—-]+|$)", text, re.IGNORECASE
            )
            if match:
                return text[match.end() :].strip()
    # Vosk sometimes joins the final vowel to the address. Accept these
    # forms only before an explicit local-only request, never a normal turn.
    if "робот" in {a.strip().casefold() for a in aliases.split(",")}:
        match = re.fullmatch(r"робот[уи][, ]+(.+)", normalize(text))
        if match and match[1] in LOCAL_ONLY and "?" not in text:
            return match[1]
    return None


def local_only(text: str, aliases: str) -> bool:
    while (tail := wake_request(text, aliases)) is not None:
        text = tail
    phrase = normalize(text)
    if phrase in LOCAL_ONLY:
        return True
    # Local STT can miss the qualifier in «тільки локально». Prefer privacy
    # on a two-word instruction, without treating longer questions as controls.
    words = phrase.split()
    return len(words) == 2 and words[-1] == "локально" and "?" not in text


def wake_name(aliases: str) -> str:
    """Prefer a Cyrillic alias for the on-screen hint and the Whisper prompt."""
    names = [alias.strip() for alias in aliases.split(",") if alias.strip()]
    return next(
        (name for name in names if re.search(r"[\u0400-\u04ff]", name)), names[0]
    )


def wake_prompt(aliases: str) -> str:
    """Bias Whisper toward the name. A real question here is echoed on noise."""
    name = wake_name(aliases)
    return f"{name}, listen to me." if name.isascii() else f"{name}, слухай мене."


def short_command(text: str, spoken: str, aliases: str) -> str:
    """Return a stop or address too short to outlast echo, or an empty string.

    Echo mixed into the start may add a word, so only the last one must be a stop.
    Words from the reply being spoken are the robot's own voice.
    """
    words = normalize_control(text).split()
    if not words or "не" in words or "not" in words:
        return ""
    command = shortcut(words[-1])
    if len(words) <= MAX_STOP_WORDS and command and command.name == "stop_speech":
        phrase = result = normalize(words[-1])
    elif (control := shortcut(text)) and control.name == "stop_speech":
        phrase = result = normalize(text)
    elif wake_request(text, aliases) is not None:
        # A clipped prefix of our own wake example is also speaker bleed.
        if any(
            re.search(rf"(?<!\w){re.escape(a.strip())}(?!\w)", spoken, re.IGNORECASE)
            for a in aliases.split(",")
            if a.strip()
        ):
            return ""
        phrase, result = normalize(text), text
    else:
        return ""
    said = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", normalize(spoken))
    return "" if said else result


def _replacement(answer: str, aliases: str) -> bool:
    """Let a distinct new request take over. Keep uncertain replies local."""
    request = wake_request(answer, aliases)
    if request is not None:
        return not prompt_reply(request)
    if shortcut(answer):
        return True
    phrase = normalize(answer)
    if re.match(r"^(?:так|ні|yes|no|не знаю|можливо|може|maybe|confirm)\b", phrase):
        return False
    return answer.rstrip().endswith("?") or bool(
        re.match(
            r"^(?:що|хто|коли|як|скільки|чому|де|розкажи|скажи|поясни|"
            r"what|who|when|how|why|where|tell|explain)\s",
            phrase,
        )
    )


class VoiceLoop:
    def __init__(self, voice, conversation: Conversation, show: Callable[[str], None]):
        self.voice = voice
        self.eyes = getattr(voice, "eyes", ignore_eyes)
        self.aliases = DEFAULT_WAKE
        self.pending = None
        self.reading_prompt = False
        self.after_enrollment = False
        self.dialog = conversation
        self.dialog.ask = self.ask
        self.show = show
        self.verify: Callable[[], None] | None = None
        self.listen = voice.listen
        self.listen_request: Callable[[int, str], str] | None = None
        self.report = conversation.chat.report
        self.duplex = conversation.limits.cancelled is not None
        self.transcription_failures = 0
        if self.duplex:
            self.dialog.cue = self._cue

    def _cue(self) -> None:
        """Say once that a slow request is still running. Speech cancels both."""
        self.show(WAITING)
        try:
            self.voice.speak(WAITING)
        except VoiceError as exc:
            self.report(str(exc))

    def _notice(self, text: str) -> None:
        """Speak about the robot's own state. It is not a reply to replay."""
        self.show(text)
        try:
            self.voice.speak(text)
        except Interrupted:
            self.show("Interrupted. Listening.")
        except VoiceError as exc:
            self.report(str(exc))

    def ask(self, question: str) -> str:
        """A real reply must start after the entire prompt has been heard."""
        self.show(question)
        # If playback aborts, the next clip may contain an early decision.
        # Never send it to the model as a reply to an older chat question.
        self.reading_prompt = self.duplex
        self.voice.speak(question)
        self.reading_prompt = False
        after = time.monotonic()
        self.show("Listening for your choice.")
        if self.duplex:
            with self.voice.capture.short_reply(after):
                answer = self._listen_for_choice()
            capture = self.voice.capture
            if answer and (
                capture.received < after or capture.gate.may_be_echo(capture.received)
            ):
                raise Interrupted
            if (
                answer
                and not self.dialog.approves(answer)
                and _replacement(answer, self.aliases)
            ):
                self.pending = answer
                raise Interrupted
        else:
            answer = self.voice.listen()
        return answer if time.monotonic() - after <= CONFIRM_SECONDS else ""

    def _handle_opt_out(self, text: str) -> str:
        if self.listen_request and local_only(text, self.aliases):
            self.listen_request = None
            self.voice.speak("Хмарне розпізнавання вимкнено.")
            raise Interrupted
        return text

    def _listen_for_choice(self) -> str:
        """An answer that could not be understood is never an approval."""
        try:
            return self._handle_opt_out(self.listen(CONFIRM_SECONDS))
        except (SpeechTooLong, TranscriptionError) as exc:
            self.report(str(exc))
            return ""

    def _speak(self, reply: str) -> None:
        self.show(reply)
        self.voice.speak(reply)

    def _turn(self, text: str) -> None:
        if self.after_enrollment and setup_reply(text):
            return
        self.after_enrollment = False
        self.eyes(Eye.PROCESSING)
        self.show(f"You: {text}")
        if self.verify:
            self.verify()
        reply = self.dialog.respond(text)
        if self.verify:
            self.verify()
        if reply:
            # Never replay visual answers or private enrollment feedback.
            if self.dialog.object_followup is None and not self.dialog.enrollment_reply:
                self.dialog.last_reply = reply
            self._speak(reply)

    def manual(self, read: Callable[[], str | None]) -> None:
        while not self.dialog.done:
            self.eyes(Eye.IDLE)
            self.show("Enter to speak, /replay to hear the last reply, /exit to quit.")
            line = read()
            if line is None or line.strip() == "/exit":
                return
            try:
                self._manual_input(line.strip())
            except VoiceError as exc:
                self.eyes(Eye.ERROR)
                self.report(f"{exc} Type /replay to hear the last reply.")
            except KeyboardInterrupt:
                self.report("Recording or playback cancelled.")

    def _manual_input(self, line: str):
        if line == "/replay":
            if self.dialog.last_reply:
                self.voice.speak(self.dialog.last_reply)
            else:
                self.report("No voice reply to replay.")
        elif line:
            self.report("Press Enter to record, or type /replay or /exit.")
        else:
            self.show("Listening. Speak now, then pause.")
            text = self.voice.listen()
            if text:
                self._turn(text)
                if self.dialog.sleeping:
                    self.dialog.sleeping = False
                    self._notice(MANUAL_STANDBY)
            else:
                self.report("No speech recognized.")

    def _handle_speech(self, text: str) -> None:
        request = wake_request(text, self.aliases)
        interrupted, self.reading_prompt = self.reading_prompt, False
        if self.dialog.sleeping and request is None:
            name = wake_name(self.aliases)
            self.show(f"Speech heard, but not the wake word. Say «{name}».")
            return
        self.dialog.sleeping = False
        if request == "":
            self._speak(LISTENING)
            self.eyes(Eye.HAPPY)
            return
        utterance = request or text
        if interrupted and prompt_reply(utterance):
            return
        self._turn(utterance)

    def _listen(self, idle: int) -> str | None:
        """Return speech, "" after the idle time, or None for unusable speech."""
        # A choice gets no prompt: it could turn noise into an approval.
        sleeping = self.dialog.sleeping
        args = (None, wake_prompt(self.aliases)) if sleeping else (idle, COMMAND_PROMPT)
        try:
            if self.listen_request and not sleeping and not self.reading_prompt:
                text = self.listen_request(idle, COMMAND_PROMPT)
            else:
                text = self.listen(*args)
        except SpeechTooLong:
            problem = TOO_LONG_CLIP
        except TranscriptionError as exc:
            self.report(str(exc))
            self.transcription_failures += 1
            if self.transcription_failures >= MAX_TRANSCRIPTION_FAILURES:
                raise
            problem = NOT_HEARD
        else:
            self.transcription_failures = 0
            text = self._handle_opt_out(text)
            if text and self.dialog.registered and not self.dialog.confirmations:
                capture = self.voice.capture
                if capture.gate.may_be_echo(capture.received):
                    # Barge-in stopped playback. Do not act on possible speaker bleed.
                    return None
            return text
        # In standby the speech was probably not meant for the robot.
        if not sleeping:
            self.eyes(Eye.ERROR)
            self._notice(problem)
        return None

    def hands_free(self, aliases: str, idle: int) -> None:
        self.aliases = aliases
        self.dialog.sleeping = True
        announced = started = False
        while not self.dialog.done:
            waiting = self.dialog.sleeping
            if not waiting:
                self.show("Listening.")
            elif not announced:
                self.show("Standby. Local microphone on.")
                if started:
                    self._notice(STANDBY)
            announced, started = waiting, True
            self.step(idle)

    def step(self, idle: int) -> None:
        """Process one queued request or listen for a fresh one."""
        text, self.pending = self.pending, None
        if text is None:
            text = self._listen(idle)
        if text is None:
            self.dialog.object_followup = None
            return
        if not text:
            self.reading_prompt = False
            self.dialog.reset()
            self.dialog.sleeping = True
            return
        try:
            self._handle_speech(text)
        except Interrupted:
            self.eyes(Eye.LISTENING)
            self.dialog.object_followup = None
            self.show("Interrupted. Listening.")
        except VoiceError as exc:
            self.dialog.object_followup = None
            # A simultaneous onset must still reach the next listen.
            # Permanent input failures surface there and close the device.
            self.report(f"{exc} Try an explicit replay or exit.")
