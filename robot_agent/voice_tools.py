"""Typed output tools propose actions. Only the voice loop can execute them."""

import re
from dataclasses import dataclass

from pydantic_ai import ToolOutput


@dataclass(frozen=True)
class Command:
    name: str
    target: str = ""
    text: str = ""


# One output tool ends the model run. Handlers never receive a database ID,
# approval flag or executable text. The model has no access to the local results.
_CONTROLS = {
    "show_help": "Describe available voice commands.",
    "stop_speech": "Stop speaking and stay active.",
    "replay_last_reply": "Repeat the last reply.",
    "sleep": "End the conversation, stay available for wake-up.",
    "exit_agent": "Quit the program completely, only on an explicit request.",
    "summarize_and_exit": "Ask to summarize this conversation and quit.",
    "list_memories": "Read saved facts.",
    "list_sessions": "List conversations.",
    "new_session": "Ask to start a fresh conversation.",
    "show_draft": "Read the unsent draft.",
    "discard_draft": "Ask to discard the draft.",
}
_PROFILES = {"list_profiles", "switch_profile", "create_profile"}


def _simple(name: str, description: str) -> ToolOutput:
    def propose() -> Command:
        return Command(name)

    return ToolOutput(propose, name=name, description=description)


def _text(name: str, description: str) -> ToolOutput:
    def propose(text: str) -> Command:
        return Command(name, text=text.strip())

    return ToolOutput(propose, name=name, description=description)


def _choice(name: str, description: str) -> ToolOutput:
    def propose(target: str = "") -> Command:
        return Command(name, target=target.strip())

    return ToolOutput(propose, name=name, description=description)


def _edit(text: str, target: str = "") -> Command:
    return Command("propose_memory_update", target.strip(), text.strip())


def voice_outputs(profiles: bool) -> list:
    outputs = [
        str,
        *(_simple(name, desc) for name, desc in _CONTROLS.items()),
        _text("propose_memory_save", "Ask to save the user's explicit fact verbatim."),
        _text("search_memories", "Find facts by a short literal search term."),
        _choice("resume_session", "Resume by list number or 'previous'."),
        _choice("propose_memory_delete", "Delete by list number or search term."),
        ToolOutput(
            _edit,
            name="propose_memory_update",
            description="Replace a fact by list number or search term with text.",
        ),
    ]
    if profiles:
        outputs.extend(
            [
                _simple("list_profiles", "List local profiles."),
                _text("create_profile", "Ask to create a profile by display name."),
                _choice("switch_profile", "Switch by display name or list number."),
            ]
        )
    return outputs


def normalize(text: str) -> str:
    folded = text.casefold().replace("\u2019", "'").replace("\u02bc", "'")
    return " ".join(folded.split()).strip(" .!?,…")


def direct_request(text: str) -> bool:
    """Do not turn examples, quoted commands or denials into actions."""
    phrase = normalize(text)
    if re.match(r"^(?:запам'ятай|запамятай|збережи факт|remember)[, ]", phrase):
        return True
    return not re.search(
        r"""["«“/]|^(?:ні|не|no|don't|do not|як|how|what if|що буде)\b|"""
        r"\b(?:поясни|уяви|explain|imagine|якщо|if)\b|"
        r"\b(?:не треба|не хочу|приклад|означає|процитуй|переклади|"
        r"цитата|сказав|сказала|translate|quote|example|means?|said|"
        r"не виходь|не видаляй|не зберігай|не запам'ятовуй)\b",
        phrase,
    )


_SHORTCUTS = {
    "show_help": ("допомога", "що ти вмієш", "help"),
    "current_local_time": ("котра година", "яка зараз година", "what time is it"),
    "stop_speech": (
        "стоп",
        "стій",
        "зупинись",
        "зупинися",
        "замовкни",
        "досить",
        "stop",
    ),
    "replay_last_reply": (
        "повтори",
        "повтори відповідь",
        "повтори останню відповідь",
        "repeat",
        "replay",
    ),
    "sleep": ("до побачення", "відпочивай", "засинай", "goodbye", "sleep"),
    "exit_agent": (
        "заверши програму",
        "вийди з програми",
        "закрий програму",
        "заверши роботу",
        "exit",
        "quit",
    ),
    "summarize_and_exit": ("підсумуй \u0456 вийди", "summarize and exit"),
    "list_memories": ("покажи мої факти", "що ти пам'ятаєш про мене", "list memories"),
    "list_sessions": ("покажи мої розмови", "список розмов", "list sessions"),
    "new_session": ("почни нову розмову", "нова розмова", "new session"),
    "show_draft": ("прочитай чернетку", "покажи чернетку", "show draft"),
    "discard_draft": ("видали чернетку", "discard draft"),
    "list_profiles": ("які є профілі", "покажи профілі", "list profiles"),
}
_PATTERNS = {
    "propose_memory_save": (
        r"(?:запам'ятай|запамятай|збережи (?:факт|на майбутнє)|remember)"
        r",?\s+(?:(?:що|that)\s+)?(?P<text>.+)"
    ),
    "search_memories": (
        r"(?:що ти пам'ятаєш про|знайди факт про|search memories) "
        r"(?P<text>.+)"
    ),
    "propose_memory_update": (
        r"(?:зміни|виправ|update) (?:факт|fact) "
        r"(?P<target>.+?) (?:на|to) (?P<text>.+)"
    ),
    "propose_memory_delete": r"(?:видали факт(?: про)?|delete fact) (?P<target>.+)",
    "resume_session": (
        r"(?:повернись до (?=попередньої\b|.+ розмови$)|відкрий розмову |resume )"
        r"(?P<target>.+)"
    ),
    "create_profile": r"(?:створи профіль|create profile) (?P<text>.+)",
    "switch_profile": (
        r"(?:перемкнись на профіль|перемкни профіль|switch profile) "
        r"(?P<target>.+)"
    ),
}


def shortcut(text: str) -> Command | None:
    phrase = normalize(text)
    phrase = re.sub(r"^(?:будь ласка|please|(?:\u0430 )?скажи)[, ]+", "", phrase)
    phrase = re.sub(r"[, ]+(?:будь ласка|please)$", "", phrase)
    phrase = re.sub(r"\b(\w+)(?:[, ]+\1\b)+", r"\1", phrase)
    for name, variants in _SHORTCUTS.items():
        if phrase in variants:
            return Command(name)
    source = text.strip().rstrip("?!.,…").replace("\u2019", "'").replace("\u02bc", "'")
    for name, pattern in _PATTERNS.items():
        if match := re.fullmatch(pattern, source, re.IGNORECASE):
            return Command(name, **match.groupdict())
    return None


def profile_command(command: Command) -> bool:
    return command.name in _PROFILES
