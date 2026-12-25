"""Enroll or remove an optional voice reference in a trusted local terminal."""

import argparse
import os
import sys
from contextlib import closing
from pathlib import Path
from time import monotonic

from dotenv import dotenv_values

from robot_agent.camera import PreviewError
from robot_agent.face_cli import _database_path
from robot_agent.face_watch import FaceWatch
from robot_agent.interrupt import Interrupted
from robot_agent.onboarding import key_directory
from robot_agent.storage import StorageError, connect
from robot_agent.voice import VoiceError

_PHRASES = (
    "Сьогодні вранці я відчинив вікно та почув спів птахів.",
    "Дорогою додому ми зайшли до маленької кав'ярні біля парку.",
    "Наступних вихідних друзі планують поїхати до Карпат.",
)
_TIMEOUT = 15


def _devices(camera):
    from robot_agent.detection import DEFAULT_VAD

    config = dotenv_values(".env")

    def setting(name):
        return (os.getenv(name, config.get(name)) or "").strip()

    if camera is None:
        camera = int(setting("AGENT_CAMERA_INDEX") or "0")
    if camera < 0:
        raise PreviewError("Use a nonnegative camera index.")
    return camera, Path(setting("AGENT_VAD_MODEL") or DEFAULT_VAD).expanduser()


def _confirm(prompt):
    if input(f"{prompt} Type YES to confirm: ").strip() != "YES":
        raise PreviewError("Cancelled. Voice reference unchanged.")


def _forget(store, owner):
    expected = store.speaker_reference(owner)
    if expected is None:
        raise PreviewError("No voice reference for this profile.")
    _confirm(f"Remove the voice reference for profile {owner!r}?")
    if not store.remove_speaker(owner, expected):
        raise PreviewError("Voice reference changed. Check the profile and retry.")
    sys.stdout.write("Voice reference removed. Face and profile preserved.\n")


def _collect(model, vad, watch, check):
    from robot_agent.detection import Detection
    from robot_agent.duplex import microphone

    samples = []
    with microphone(Detection(), vad) as capture:
        capture.permitted = watch.valid
        for number, phrase in enumerate(_PHRASES, 1):
            check()
            sys.stdout.write(f"Read aloud ({number}/{len(_PHRASES)}) — {phrase}\n")
            sys.stdout.flush()
            capture.discard()
            deadline = monotonic() + _TIMEOUT
            clip = capture.next_clip(_TIMEOUT)
            check()
            if not clip or not clip[0] or clip[1] or monotonic() > deadline:
                raise PreviewError("No clear sample. Restart in a quiet room.")
            samples.append(model.sample(clip[0]))
            del clip
            if capture.cancelled():
                raise Interrupted
    return samples


def _record(store, owner, rows, camera):
    from robot_agent.face_store import FaceVault
    from robot_agent.speaker import PIPELINE, SpeakerModel, reference
    from robot_agent.speaker_store import SpeakerVault

    index, vad = _devices(camera)
    keys = key_directory()
    faces = FaceVault(keys)
    known = {row[0]: faces.open(*row) for row in rows}
    model = SpeakerModel()
    with FaceWatch(index, known) as watch:

        def check():
            if watch.owner != owner or not watch.valid():
                raise PreviewError("Keep only the requested person in view.")
            if store.face_references() != rows:
                raise PreviewError("Face references changed. Restart enrollment.")

        check()
        samples = _collect(model, vad, watch, check)
        check()
        payload = SpeakerVault(keys).seal(owner, PIPELINE, reference(samples))
        face = next(row for row in rows if row[0] == owner)
        store.check_access = check
        try:
            store.enroll_speaker(owner, face, PIPELINE, payload)
        finally:
            store.check_access = None


def _enroll(store, args):
    owner = args.user_id
    rows = store.face_references()
    if not any(row[0] == owner for row in rows):
        raise PreviewError("Link this profile with face_cli before voice enrollment.")
    if store.speaker_reference(owner) is not None:
        raise PreviewError("Voice already linked. Use forget before replacing it.")
    _confirm(
        f"Allow camera and microphone access for profile {owner!r} to save an "
        "encrypted voice template locally for checks after face recognition? "
        "Audio stays in memory. No automatic updates. Remove it with forget. "
        "Proceed only with the speaker's consent in a quiet room."
    )
    _record(store, owner, rows, args.camera)
    sys.stdout.write("Voice reference saved. No chat started.\n")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, help="override AGENT_DB_PATH")
    parser.add_argument("--camera", type=int, help="override AGENT_CAMERA_INDEX")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("enroll", "forget"):
        actions.add_parser(action).add_argument("--user-id", required=True)
    args = parser.parse_args(argv)
    try:
        path = _database_path(args.db)
        if not path.is_file():
            raise PreviewError("Database missing. Check --db.")
        with closing(connect(path)) as store:
            if args.action == "forget":
                _forget(store, args.user_id)
            else:
                _enroll(store, args)
    except (PreviewError, StorageError, VoiceError) as exc:
        sys.stderr.write(f"{exc}\n")
        return 1
    except (EOFError, KeyboardInterrupt, Interrupted):
        sys.stderr.write("Voice setup interrupted.\n")
        return 1
    except (ImportError, OSError, ValueError, RuntimeError):
        sys.stderr.write("Check local speaker dependencies, models and settings.\n")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
