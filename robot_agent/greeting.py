"""Local greeting at the start of a verified voice encounter."""

import argparse
import sys
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from robot_agent import tools
from robot_agent.camera import PreviewError
from robot_agent.identity import UserProfile
from robot_agent.onboarding import preferred_name
from robot_agent.storage import ConversationStore, StorageError, connect

_SHORT_RETURN = timedelta(minutes=2)
_RECENT_RETURN = timedelta(minutes=30)


def _safe(name: str, owner: str) -> bool:
    # Older development profiles may contain arbitrary terminal input.
    try:
        return preferred_name(name) == name and name.casefold() != owner.casefold()
    except PreviewError:
        return False


def greeting(
    store: ConversationStore,
    profile: UserProfile,
    *,
    request: str,
    now: datetime | None = None,
) -> str:
    """Call once per verified wake, never on a frame or a brief resumption."""
    try:
        now = now or tools.read_local_clock()
    except tools.ClockReadError:
        return "" if request else "Слухаю."
    if now.tzinfo is None:
        now = now.astimezone()
    previous, address = store.start_encounter(profile.user_id, now)
    if request:
        return ""
    name = address or profile.display_name
    suffix = f", {name}" if _safe(name, profile.user_id) else ""
    return _welcome(previous, now, suffix)


def _welcome(previous: datetime | None, now: datetime, suffix: str) -> str:
    if previous is None or previous.tzinfo is None or previous > now:
        return f"Привіт{suffix}!"
    elapsed = now - previous
    if elapsed < _SHORT_RETURN:
        return "Слухаю."
    if elapsed < _RECENT_RETURN:
        return "Я тут. Слухаю."
    if previous.date() == now.date():
        return f"Знову привіт{suffix}!"
    return f"Привіт{suffix}! Як справи?"


def _change_address(store: ConversationStore, owner: str, clear: bool) -> None:
    if store.user_display_name(owner) is None:
        raise PreviewError("Unknown profile. Check the database and user ID.")
    address = None
    action = "Clear the custom greeting name"
    if not clear:
        address = input("Name as the robot should say it (e.g. Юро): ").strip()
        if not _safe(address, owner):
            raise PreviewError("Enter one given name or vocative form.")
        action = f"Use {address!r} for greetings"
    if input(f"{action} for profile {owner!r}? Type YES: ").strip() != "YES":
        raise PreviewError("Cancelled. Greeting unchanged.")
    store.set_address(owner, address)
    sys.stdout.write("Greeting updated. Profile name unchanged.\n")


def main(argv=None) -> int:
    """Change one spoken address from a trusted local terminal."""
    from robot_agent.face_cli import _database_path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--db", type=Path, help="override AGENT_DB_PATH")
    parser.add_argument("--user-id", required=True, help="exact local profile ID")
    parser.add_argument("--clear", action="store_true", help="use the profile name")
    args = parser.parse_args(argv)
    try:
        path = _database_path(args.db)
        if not path.is_file():
            raise PreviewError("Database missing. Check --db.")
        with closing(connect(path)) as store:
            _change_address(store, args.user_id, args.clear)
    except (PreviewError, StorageError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except (OSError, ValueError, RuntimeError):
        sys.stderr.write("Check the local database and terminal configuration.\n")
        return 1
    except (EOFError, KeyboardInterrupt):
        sys.stderr.write("Cancelled.\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
