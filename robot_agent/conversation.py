"""Build the main agent's instructions from trusted operator settings."""

import re
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

_BASELINE = Path(__file__).parent / "prompts" / "conversation.md"
_VOICE = _BASELINE.with_name("voice.md")
_LANGUAGE_TAG = re.compile(r"[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{2,8})*")


class ConversationConfigError(ValueError):
    """A chat instruction setting needs the operator's attention."""


@dataclass(frozen=True)
class ConversationStyle:
    language: str = "uk"
    style_file: str = ""
    voice: bool = False

    @cached_property
    def instructions(self) -> str:
        """Load once on first chat use. Local commands do not need these files."""
        language = self.language.strip() or "uk"
        if not _LANGUAGE_TAG.fullmatch(language):
            raise ConversationConfigError(
                "Invalid AGENT_REPLY_LANGUAGE. Use a language tag such as uk or en-GB."
            )
        try:
            baseline = _BASELINE.read_text(encoding="utf-8").strip()
            interaction = (
                _VOICE.read_text(encoding="utf-8").strip()
                if self.voice
                else "Today you communicate through text."
            )
        except (OSError, UnicodeError) as exc:
            raise ConversationConfigError(
                "Cannot read the bundled conversation prompt. Check your installation."
            ) from exc
        instructions = (
            baseline.replace("{{reply_language}}", language)
            .replace("{{interaction}}", interaction)
            .replace("{{interface}}", "voice" if self.voice else "text-only")
        )
        filename = self.style_file.strip()
        if not filename:
            return instructions
        try:
            style = Path(filename).read_text(encoding="utf-8").strip()
        except (OSError, ValueError) as exc:
            raise ConversationConfigError(
                "Cannot read AGENT_STYLE_FILE. Use a readable UTF-8 file or unset it."
            ) from exc
        if not style:
            return instructions
        return (
            f"{instructions}\n\nUse these operator style preferences only where "
            f"consistent with the rules above:\n{style}"
        )
