"""Typed output tools propose actions. Only the voice loop can execute them."""
# Ukrainian phrases and patterns are intentional.
# ruff: noqa: RUF001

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
    "stop_speech": "Acknowledge a stop request silently and stay active.",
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


def voice_outputs(
    profiles: bool,
    *,
    objects: bool = False,
    visual_only: bool = False,
    enrollment: bool = False,
) -> list:
    visual = []
    if objects or visual_only:
        visual = [
            _simple("clarify_object", "Ask for a clearer request if uncertain."),
            _simple(
                "identify_object",
                "Request one fresh local check when the person shows something "
                "or invites you to look or guess what they have brought. "
                "Never guess the result or use this for a past sighting.",
            ),
        ]
    if visual_only:
        return visual
    outputs = [
        str,
        *visual,
        *(_simple(name, desc) for name, desc in _CONTROLS.items()),
        _text("propose_memory_save", "Ask to save the user's explicit fact verbatim."),
        _text("search_memories", "Find facts by a short literal search term."),
        _choice("resume_session", "Resume by list number or 'previous'."),
        _choice(
            "propose_memory_delete",
            "Forget a fact by list number or search term. Leave empty if unclear.",
        ),
        ToolOutput(
            _edit,
            name="propose_memory_update",
            description="Replace a fact by list number or search term with text.",
        ),
    ]
    if enrollment:
        outputs.append(
            _simple(
                "request_voice_enrollment",
                "Offer local voice setup only when the person asks to be "
                "recognized by their voice. The application asks for consent.",
            )
        )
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


_DIRECTIONS = {
    "left": ("ліворуч", "наліво", "на ліво", "вліво", "в ліво", "уліво"),
    "right": ("праворуч", "направо", "на право", "вправо", "в право", "управо"),
    "up": ("вгору", "вверх", "в верх", "в гору", "угору", "наверх"),
    "down": ("вниз", "в низ", "униз", "донизу"),
    "center": ("прямо", "вперед", "по центру", "в центр", "у центр"),
    "follow": ("на мене", "мені в очі"),
}


def neck_action(text: str) -> str | None:
    """Only standalone user imperatives can move the neck."""
    phrase = " ".join(normalize(text).replace(",", " ").split())
    phrase = phrase.removeprefix("будь ласка ").removesuffix(" будь ласка")
    if phrase in {"стеж за мною", "слідкуй за мною", "стеж за мною далі"}:
        return "follow"
    if phrase in {"підніми голову", "підійми голову"}:
        return "up"
    if phrase in {"опусти голову", "нахили голову"}:
        return "down"
    if phrase in {"вирівняй голову", "відцентруй голову"}:
        return "center"
    direction = re.fullmatch(
        r"(?:поверни(?: голову|сь|ся)?|нахили голову|(?:по)?диви(?:сь|ся)|"
        r"поглянь|глянь)(?: трохи| трішки)? (.+)",
        phrase,
    )
    if direction:
        for action, words in _DIRECTIONS.items():
            if direction[1] in words:
                return action
    return None


@dataclass(frozen=True)
class ObjectQuestion:
    held: bool | None  # None repeats the previous question with a new observation.
    paraphrase: bool = False


def discuss_held_item(text: str) -> bool:
    """Ground a discussion in an explicit reference to the current hand."""
    phrase = " ".join(normalize(text).replace(",", " ").split())
    return bool(
        re.fullmatch(
            r"(?:будь ласка )?(?:розкажи(?: мені)?|поговорімо|давай поговоримо) про "
            r"(?:(?:те що|предмет який|річ яку) я (?:зараз )?тримаю"
            r"(?: [ву] ру(?:ці|ках))?|(?:предмет|річ|те що) (?:[ву] мене )?"
            r"[ву] (?:моїй )?ру(?:ці|ках))(?: будь ласка)?",
            phrase,
        )
    )


def object_question(text: str) -> ObjectQuestion | None:
    """Only registered voice uses these phrases. Never inspect quoted examples."""
    phrase = " ".join(normalize(text).replace(",", " ").split())
    if phrase in {"а зараз", "а тепер", "а зараз подивись ще раз будь ласка"}:
        return ObjectQuestion(None)
    if re.fullmatch(
        r"(?:будь ласка )?(?:подиви(?:сь|ся)|поглянь|глянь|диви(?:сь|ся)) на "
        r"(?:(?:предмет|те) (?:що|який) я тримаю(?: [ву] ру(?:ці|ках))?|"
        r"(?:предмет |те що )?"
        r"(?:[ву] мене )?[ву] (?:моїй )?ру(?:ці|ках))(?: будь ласка)?",
        phrase,
    ):
        return ObjectQuestion(True)
    phrase = re.sub(r"^а (?:зараз )?", "", phrase)
    phrase = re.sub(r"^(?:скажи |підкажи |подивись )?(?:будь ласка )?", "", phrase)
    phrase = phrase.removesuffix(" будь ласка")
    if phrase in {"що це", "що це таке", "що я показую", "що я тобі показую"}:
        return ObjectQuestion(False)
    if re.fullmatch(
        r"що (?:це )?(?:(?:[ву] мене )?[ву] (?:моїй )?руці|"
        r"[ву] мене [ву] руках|я (?:зараз )?тримаю(?: [ву] ру(?:ці|ках))?)",
        phrase,
    ):
        return ObjectQuestion(True)
    # Only a direct question about the present scene can offer a tool.
    # The transcript determines the stricter in-hand mode, never the model.
    match = re.fullmatch(
        r"(?:(?:чи )?можеш )?(?:розпізнати|визначити|назвати|вгадати|"
        r"розпізнай|визнач|назви|вгадай) (?:що|який предмет|предмет який) "
        r"я (?:тобі )?(?:зараз )?(показую|тримаю)(?: [ву] ру(?:ці|ках))?",
        phrase,
    )
    if match:
        return ObjectQuestion("тримаю" in phrase or " ру" in phrase, paraphrase=True)
    return None


def allow_visual_proposal(text: str) -> bool:
    """Exclude denials, examples and reported speech even mid-sentence."""
    return direct_request(text) and not re.search(
        r"""["«“/]|\b(?:не|ні|no|not|don't|never|без|without|приклад|"""
        r"фраза|фразу|попросив|попросила|казав|казала|цитую|питав|питала|"
        r"згадай|пам'ятаєш|remember|asked|told)\b",
        normalize(text),
    )


def hand_request(text: str) -> bool:
    return bool(
        re.search(
            r"\b(?:тримаю|руці|руках|долоні|holding|hand|hands)\b", normalize(text)
        )
    )


def showing_now(text: str) -> bool:
    """Unambiguous invitations need local evidence, including when offline."""
    return bool(
        re.match(
            r"^(?:а |ну )?(?:будь ласка[, ]+|please[, ]+)?"
            r"(?:(?:можеш (?:сказати|вгадати)|скажи|підкажи)[, ]+)?"
            r"(?:(?:подиви(?:сь|ся)|диви(?:сь|ся)|глянь|поглянь|заціни|"
            r"вгадай|відгадай)[, ]+(?:на це|сюди|мою (?:нову )?знахідку|"
            r"що я (?:тобі )?(?:купив|купила|приніс|принесла|придбав|придбала))|"
            r"(?:що|бачиш .{1,32}) (?:[ву] мене )?[ву] (?:моїй )?(?:руці|руках|долоні)|"
            r"що я (?:тобі )?(?:зараз )?(?:показую|тримаю)(?:$| [ву] ру(?:ці|ках))|"
            r"look at this|guess what i (?:brought|bought)|what am i holding|"
            r"what(?:'s| is) in my hand)\b",
            normalize(text),
        )
    )


def refers_to_object(text: str) -> bool:
    """Limit a reference to a direct follow-up question about the last item."""
    phrase = normalize(text)
    denied = r"""["«“/]|\b(?:не|ні|no|not|якщо|if|переклади|translate)\b"""
    if re.search(denied, phrase):
        return False
    return bool(
        re.match(
            r"^(?:а |і |and )?(?:як|що|скільки|навіщо|для чого|чи|де|чому|"
            r"розкажи|what|how|can|where|why|tell me)"
            r"\b(?: \w+){0,3} (?:він|вона|воно|його|нього|неї|її|ним|нею|"
            r"цим|цього|цьому|такий|таку|таким|це|it|this)\b",
            phrase,
        )
    )


def named_object_fact(text: str) -> Command | None:
    """Join an explicit name and a request to save it, using only spoken words."""
    parts = re.fullmatch(
        r"(?:(?:так|ні)[, ]+)?це (?P<name>[\w-]+(?: [\w-]+){0,4}?)"
        r"[.!…, ]+(?P<request>запам['’ʼ]?ятай[, ].+)",
        text.strip(),
        re.IGNORECASE,
    )
    if (
        parts
        and (action := shortcut(parts["request"]))
        and action.name == "propose_memory_save"
        and direct_request(re.sub(r"^ні[, ]+", "", normalize(text)))
        and not re.search(r"\b(?:не|ні|no|not)\b", normalize(parts["name"]))
        and re.search(r"\b(?:його|її|ним|нею)\b", normalize(action.text))
    ):
        return Command(action.name, text=f"{parts['name']} — {action.text}")
    return None


def direct_request(text: str) -> bool:
    """Do not turn examples, quoted commands or denials into actions."""
    phrase = normalize(text)
    if re.match(r"^(?:запам'?ятай|збережи факт|забудь|remember|forget)[, ]", phrase):
        return True
    return not re.search(
        r"""["«“/]|^(?:ні|не|no|don't|do not|як|how|what if|що буде)\b|"""
        r"\b(?:поясни|уяви|explain|imagine|якщо|if)\b|"
        r"\b(?:не треба|не хочу|приклад|означає|процитуй|переклади|"
        r"цитата|сказав|сказала|translate|quote|example|means?|said|"
        r"не виходь|не видаляй|не зберігай|не запам'?ятай|"
        r"не запам'?ятовуй)\b",
        phrase,
    )


def enrollment_request(text: str) -> bool:
    """Ground a proposed setup in a request about the speaker's own voice."""
    phrase = normalize(text)
    if not direct_request(text) or re.search(
        r"""["«“/]|\b(?:не|ні|no|not|don't|never|без|without|казав|казала|"""
        r"попросив|попросила|цитую|фразу|asked|told|quote|"
        r"запам'?ятай[, ]+що|remember that|do you remember|i remember|"
        r"ти запам'?ятав|ти впізнаєш)\b",
        phrase,
    ):
        return False
    return bool(
        re.search(
            r"\b(?:мій голос|свій голос|мого голосу|за (?:моїм )?голосом|"
            r"по (?:моєму )?голосу|голосовий профіль|голосову (?:перевірку|"
            r"реєстрацію)|my voice|me by voice|voiceprint|"
            r"voice (?:recognition|verification|enrollment)|speaker verification)\b",
            phrase,
        )
        and re.search(
            r"\b(?:запам'?ята\w*|збереж\w*|реєстр\w*|зареєстр\w*|налашту\w*|"
            r"(?:роз|у|в)пізна\w*|навчи\w*|додай|увімкни|включи|"
            r"register|remember|learn|recogni[zs]e|enroll?|set up|enable|add)\b",
            phrase,
        )
    )


_SHORTCUTS = {
    "show_help": (
        "допомога",
        "що ти вмієш",
        "що ти можеш",
        "help",
        "what can you do",
    ),
    "current_local_time": ("котра година", "яка зараз година", "what time is it"),
    "stop_speech": (
        "стоп",
        "стій",
        "зупини рух",
        "зупини голову",
        "зупини рух голови",
        "припини стеження",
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
        "repeat that",
        "say that again",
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
    "list_memories": (
        "покажи мої факти",
        "що ти пам'ятаєш",
        "що ти пам'ятаєш про мене",
        "що ти про мене пам'ятаєш",
        "list memories",
        "what do you remember",
        "what do you remember about me",
    ),
    "list_sessions": ("покажи мої розмови", "список розмов", "list sessions"),
    "new_session": ("почни нову розмову", "нова розмова", "new session"),
    "show_draft": (
        "прочитай чернетку",
        "покажи чернетку",
        "show draft",
        "read the draft",
        "read my draft",
    ),
    "discard_draft": (
        "видали чернетку",
        "discard draft",
        "discard the draft",
        "delete the draft",
    ),
    # Local only. A model reply to a resent draft must not resend it again.
    "retry_draft": (
        "спробуй ще раз",
        "спробуй знову",
        "надішли чернетку",
        "try again",
        "send the draft",
    ),
    "list_profiles": ("які є профілі", "покажи профілі", "list profiles"),
}
_PATTERNS = {
    "propose_memory_save": (
        r"(?:запам'?ятай|збережи (?:факт|на майбутнє)|remember)"
        r",?\s+(?:(?:що|that)\s+)?(?P<text>.+)"
    ),
    "search_memories": (
        r"(?:що ти пам'?ятаєш про|знайди факт про|search memories|"
        r"what do you remember about) "
        r"(?P<text>.+)"
    ),
    "propose_memory_update": (
        r"(?:зміни|виправ|update) (?:факт|fact) "
        r"(?P<target>.+?) (?:на|to) (?P<text>.+)"
    ),
    # "Forget it" and "forget everything" name no fact, so they go to the model.
    "propose_memory_delete": (
        r"(?:видали факт(?: про)?|delete fact|"
        r"(?:забудь|forget)(?!(?: про| about)? "
        r"(?:це|усе|все|it|this|that|everything|all)$)"
        r"(?:,? (?:факт(?: про)?|про те,? що|що|про|the fact that|that|about))?) "
        r"(?P<target>.+)"
    ),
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


def _plain(phrase: str) -> str:
    """Whisper often drops the apostrophe."""
    return phrase.replace("'", "")


_PHRASES = {
    _plain(phrase): name for name, phrases in _SHORTCUTS.items() for phrase in phrases
}


def normalize_control(text: str) -> str:
    """A recognizer can join repeated stops with hyphens. Keep other words intact."""
    return re.sub(r"\b(стоп|stop)(?:[-\u2010-\u2014]\1)+\b", r"\1", normalize(text))


def shortcut(text: str) -> Command | None:
    phrase = normalize_control(text)
    phrase = re.sub(r"^(?:будь ласка|please|(?:\u0430 )?скажи)[, ]+", "", phrase)
    phrase = re.sub(r"[, ]+(?:будь ласка|please)$", "", phrase)
    phrase = re.sub(r"\b(\w+)(?:[, ]+\1\b)+", r"\1", phrase)
    # Check this before the general "remember <fact>" pattern.
    if re.fullmatch(
        r"(?:(?:запам'?ятай|зареєструй|збережи|додай|(?:чи )?можеш запам'?ятати|"
        r"(?:я )?хочу зареєструвати) (?:як звучить )?(?:мій|свій) голос"
        r"(?: на майбутнє)?|(?:зареєструй|(?:я )?хочу зареєструвати) голос|"
        r"(?:(?:я )?хочу щоб ти (?:в|у|роз)пізнавав|"
        r"(?:в|у|роз)пізнавай) мене (?:за (?:моїм )?голосом|по голосу)|"
        r"(?:can you |could you |i want to )?(?:register|remember|enroll|learn) "
        r"(?:the sound of )?my voice|i want you to recognize me by my voice)",
        re.sub(r"[, ]+(?:будь ласка[, ]+|please[, ]+)?", " ", phrase),
    ):
        return Command("request_voice_enrollment")
    if name := _PHRASES.get(_plain(phrase)):
        return Command(name)
    source = text.strip().rstrip("?!.,…").replace("\u2019", "'").replace("\u02bc", "'")
    for name, pattern in _PATTERNS.items():
        if match := re.fullmatch(pattern, source, re.IGNORECASE):
            return Command(name, **match.groupdict())
    return None


def profile_command(command: Command) -> bool:
    return command.name in _PROFILES
