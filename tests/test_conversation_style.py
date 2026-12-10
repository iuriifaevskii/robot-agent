"""The operator controls chat style independently of summaries and local commands."""

from pathlib import Path

import pytest

from robot_agent.agent import SUMMARY_INSTRUCTION
from robot_agent.conversation import ConversationStyle
from tests.test_cli import _message_rows
from tests.test_sessions import _ready
from tests.test_summary import _install, _run


@pytest.mark.parametrize(
    ("setting", "language"), [(None, "uk"), (" ", "uk"), ("pl", "pl")]
)
def test_language_reaches_the_chat_from_another_working_directory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, setting: str | None, language: str
) -> None:
    _ready(monkeypatch)
    monkeypatch.chdir(tmp_path)
    if setting is not None:
        monkeypatch.setenv("AGENT_REPLY_LANGUAGE", setting)
    backend = _install(monkeypatch)
    _run(monkeypatch, ["Hello"])

    instructions = backend.main[0].init["instructions"]
    assert isinstance(instructions, str)
    assert f"default reply language is {language}." in instructions
    assert "{{reply_language}}" not in instructions


def test_empty_style_and_cached_file(tmp_path: Path) -> None:
    path = tmp_path / "style.txt"
    path.write_text("  ", encoding="utf-8")
    baseline = ConversationStyle("en-GB").instructions
    assert ConversationStyle("en-GB", str(path)).instructions == baseline
    path.write_text("Use occasional dry humor.", encoding="utf-8")
    style = ConversationStyle("en-GB", str(path))
    assert "Use occasional dry humor." in style.instructions
    path.unlink()
    assert "Use occasional dry humor." in style.instructions


def test_bundled_style_file_loads_after_the_baseline() -> None:
    path = Path(__file__).parent.parent / "style.md"
    baseline = ConversationStyle("uk").instructions
    instructions = ConversationStyle("uk", str(path)).instructions
    assert instructions.startswith(baseline)
    assert path.read_text(encoding="utf-8").strip() in instructions


def test_relative_style_file_only_affects_chat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ready(monkeypatch)
    monkeypatch.chdir(tmp_path)
    Path("tone.txt").write_text("Keep a relaxed tone.", encoding="utf-8")
    monkeypatch.setenv("AGENT_STYLE_FILE", "tone.txt")
    monkeypatch.setenv("AGENT_SUMMARY_AFTER_TURNS", "1")
    backend = _install(monkeypatch, ["A summary"])
    _run(monkeypatch, ["first", "second", "/exit --summarize"])

    assert len(backend.main) == 2
    assert backend.main[1].history
    assert "Keep a relaxed tone." in str(backend.main[1].init["instructions"])
    assert backend.summarizer[0].init["instructions"] == SUMMARY_INSTRUCTION


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("AGENT_REPLY_LANGUAGE", "uk\nnew instructions"),
        ("AGENT_STYLE_FILE", "missing.txt"),
        ("AGENT_STYLE_FILE", "invalid-utf8.txt"),
    ],
)
def test_bad_chat_configuration_still_allows_local_commands(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: str,
    value: str,
) -> None:
    database = _ready(monkeypatch)
    monkeypatch.chdir(tmp_path)
    Path("invalid-utf8.txt").write_bytes(b"\xff")
    monkeypatch.setenv(key, value)
    backend = _install(monkeypatch)
    _run(monkeypatch, ["hello", "/memory save green tea", "/memory list"])

    captured = capsys.readouterr()
    assert captured.err.count(key) == 1
    assert "green tea" in captured.out
    assert _message_rows(database) == []
    assert backend.main == backend.summarizer == []
