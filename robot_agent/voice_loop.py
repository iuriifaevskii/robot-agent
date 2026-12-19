"""One conversation controller for push-to-talk and hands-free turns."""

import re
import time
from collections.abc import Callable

from robot_agent.commands import CONFIRM_SECONDS, Conversation
from robot_agent.interrupt import Interrupted
from robot_agent.voice import VoiceError
from robot_agent.voice_tools import normalize, shortcut

DEFAULT_WAKE = "Robot,Робот"


def wake_request(text: str, aliases: str) -> str | None:
    """Return None for no address, an empty string for a wake-only call."""
    for alias in aliases.split(","):
        if alias.strip():
            match = re.match(
                rf"^{re.escape(alias.strip())}(?:[\s,.!?:…—-]+|$)", text, re.IGNORECASE
            )
            if match:
                return text[match.end() :].strip()
    return None


class VoiceLoop:
    def __init__(self, voice, conversation: Conversation, show: Callable[[str], None]):
        self.voice = voice
        self.pending = None
        self.dialog = conversation
        self.dialog.ask = self.ask
        self.show = show
        self.report = conversation.chat.report
        self.duplex = conversation.limits.cancelled is not None

    def ask(self, question: str) -> str:
        """A real reply must start after the entire prompt has been heard."""
        self.show(question)
        self.voice.speak(question)
        after = time.monotonic()
        self.show("Listening for your choice.")
        if self.duplex:
            answer = self.voice.listen(CONFIRM_SECONDS)
            if answer and self.voice.capture.received < after:
                # Speech can begin just before the last output buffer drains.
                # It is a replacement turn, never an answer to this prompt.
                if normalize(answer) not in {"так", "yes", "confirm", "підтверджую"}:
                    self.pending = answer
                raise Interrupted
        else:
            answer = self.voice.listen()
        new_request = shortcut(answer)
        if self.duplex and new_request:
            self.pending = answer
            raise Interrupted
        return answer if time.monotonic() - after <= CONFIRM_SECONDS else ""

    def _speak(self, reply: str) -> None:
        self.show(reply)
        self.voice.speak(reply)

    def _turn(self, text: str) -> None:
        self.show(f"You: {text}")
        reply = self.dialog.respond(text)
        if reply:
            self.dialog.last_reply = reply
            self._speak(reply)

    def manual(self, read: Callable[[], str | None]) -> None:
        while not self.dialog.done:
            self.show("Enter to speak, /replay to hear the last reply, /exit to quit.")
            line = read()
            if line is None or line.strip() == "/exit":
                return
            try:
                self._manual_input(line.strip())
            except VoiceError as exc:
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
            else:
                self.report("No speech recognized.")

    def hands_free(self, aliases: str, idle: int) -> None:
        self.dialog.sleeping = True
        while not self.dialog.done:
            waiting = self.dialog.sleeping
            self.show("Standby. Local microphone on." if waiting else "Listening.")
            text, self.pending = self.pending, None
            if text is None:
                text = self.voice.listen(None if waiting else idle)
            if not text:
                self.dialog.reset()
                self.dialog.sleeping = True
                continue
            request = wake_request(text, aliases)
            if waiting and request is None:
                continue
            self.dialog.sleeping = False
            try:
                if request == "":
                    self._speak("Слухаю.")
                else:
                    self._turn(request if request is not None else text)
            except Interrupted:
                self.show("Interrupted. Listening.")
            except VoiceError as exc:
                self.dialog.limits.check_active()
                self.report(f"{exc} Try an explicit replay or exit.")
