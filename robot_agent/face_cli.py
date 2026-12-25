"""Local face diagnostics for a trusted operator. Never opens a chat session."""

import argparse
import os
import sys
from contextlib import closing
from pathlib import Path

from dotenv import dotenv_values

from robot_agent.camera import PreviewError
from robot_agent.face_capture import capture
from robot_agent.faces import MIN_SCORE, PIPELINE, match, reference, similarity
from robot_agent.identity import InvalidDisplayName, validate_name
from robot_agent.storage import StorageError, connect


def _arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="override AGENT_DB_PATH")
    parser.add_argument("--camera", type=int, default=0)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("profiles", help="show local IDs and enrollment status")
    enroll = actions.add_parser("enroll", help="capture one consenting person")
    target = enroll.add_mutually_exclusive_group(required=True)
    target.add_argument("--user-id", help="link an existing profile by exact ID")
    target.add_argument("--new", action="store_true", help="create a new profile")
    actions.add_parser("identify", help="one local match, without opening a session")
    remove = actions.add_parser("forget", help="unlink a face but keep its profile")
    remove.add_argument("--user-id", required=True)
    args = parser.parse_args(argv)
    if getattr(args, "user_id", None) == "":
        parser.error("--user-id must be nonempty")
    if args.camera < 0:
        parser.error("--camera must be zero or greater")
    return args


def _database_path(override: Path | None) -> Path:
    if override is not None:
        return override.expanduser()
    raw = os.getenv("AGENT_DB_PATH")
    if raw is None:
        raw = dotenv_values(".env").get("AGENT_DB_PATH")
    return Path((raw or "").strip() or "robot-agent.sqlite3").expanduser()


def _confirm(prompt):
    if input(f"{prompt} Type YES to confirm: ").strip() != "YES":
        raise PreviewError("Cancelled. No face reference changed.")


def _name(store, owner):
    name = store.user_display_name(owner)
    if name is None:
        raise PreviewError("Unknown profile. Check the database and user ID.")
    return name


def _enroll(store, args, cv, vault_type):
    owner = args.user_id
    name = _name(store, owner) if owner else validate_name(input("New display name: "))
    rows = store.face_references()
    if any(key == owner for key, _, _ in rows):
        raise PreviewError("Face already linked. Remove the old link before replacing.")
    target = f"existing profile {owner}" if owner else "a new profile"
    _confirm(
        f"Save an encrypted face reference for {name!r} under {target} "
        "until removed with forget? Only proceed with the person's consent."
    )
    samples = capture(cv, args.camera, enroll=True)
    vector = reference(samples)
    vault = vault_type(_key_directory(), create=not rows)
    for row in rows:
        existing = vault.open(*row)
        if max(similarity(v, existing) for v in [*samples, vector]) >= MIN_SCORE:
            raise PreviewError("Possible duplicate face. Check existing profiles.")
    linked = store.enroll_face(
        user_id=owner,
        display_name=None if owner else name,
        pipeline=PIPELINE,
        seal=lambda key: vault.seal(key, vector),
        expected=rows,
    )
    sys.stdout.write(f"Face linked to {linked}. No chat started.\n")


def _key_directory():
    return Path.home() / ".robot-agent"


def _identify(store, args, cv, vault_type):
    rows = store.face_references()
    if not rows:
        raise PreviewError("No face references. Enroll a consenting person first.")
    vault = vault_type(_key_directory())
    known = {row[0]: vault.open(*row) for row in rows}
    samples = capture(cv, args.camera, enroll=False)
    owner = match(samples, known)
    if owner is None or rows != store.face_references():
        raise PreviewError("No unambiguous match. No profile selected.")
    name = _name(store, owner)
    sys.stdout.write(f"Local match: {name!r} ({owner}). No chat started.\n")


def _command(store, args):
    if args.action == "profiles":
        linked = {row[0] for row in store.face_references()}
        for owner, name in store.list_users():
            status = "linked" if owner in linked else "unlinked"
            sys.stdout.write(f"{owner}  {name!r}  {status}\n")
        return
    if args.action == "forget":
        name = _name(store, args.user_id)
        rows = store.face_references()
        selected = next((row for row in rows if row[0] == args.user_id), None)
        if selected is None:
            raise PreviewError("This profile has no face reference.")
        _confirm(f"Remove the face reference for {name!r} ({args.user_id})?")
        if not store.remove_face(selected):
            raise PreviewError("Reference changed. Check the profile and retry.")
        sys.stdout.write("Face reference removed. Profile and history preserved.\n")
        return
    try:
        import cv2

        from robot_agent.face_store import FaceVault
    except (ImportError, OSError) as exc:
        raise PreviewError("Run bash scripts/setup-camera.sh first.") from exc
    try:
        if args.action == "enroll":
            _enroll(store, args, cv2, FaceVault)
        else:
            _identify(store, args, cv2, FaceVault)
    except cv2.error as exc:
        raise PreviewError("Check the models, camera and display.") from exc


def main(argv=None) -> int:
    args = _arguments(argv)
    try:
        path = _database_path(args.db)
    except (OSError, ValueError, RuntimeError):
        sys.stderr.write("Check the database path and local configuration.\n")
        return 1
    try:
        if not path.is_file() and not getattr(args, "new", False):
            raise PreviewError("Database missing. Check --db or use enroll --new.")
        with closing(connect(path)) as store:
            _command(store, args)
    except (PreviewError, InvalidDisplayName, StorageError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except (EOFError, KeyboardInterrupt):
        sys.stderr.write("Cancelled.\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
