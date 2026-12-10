"""Run scripted chat scenarios through the real CLI and write a transcript.

Opt-in and live: every ordinary chat line is a paid OpenAI request. Pass --live
to run. Without it the script only prints how many requests the scenarios need.
The OpenAI key is read by the application from its normal configuration and is
never read, passed or printed here. Each scenario gets a fresh temporary SQLite
file. Tests do not run this script.

    .venv/bin/python eval/run_eval.py --live [--max-requests 25] [--only NAME]
"""

import argparse
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCENARIOS = Path(__file__).with_name("scenarios.json")
LOCAL_COMMANDS = ("/exit", "/new", "/sessions", "/resume", "/time", "/memory")
LOCAL_COMMANDS += ("/user", "/draft", "/help")
RUN_TIMEOUT_SECONDS = 240
PROVIDER_FAILURES = ("Agent request failed", "Missing configuration")
USER_PLACEHOLDER = re.compile(r"\{user:([^}]+)\}")
SECRET_LIKE = re.compile(r"sk-[A-Za-z0-9_-]{8,}")


@dataclass(frozen=True)
class Scenario:
    name: str
    env: dict[str, str]
    runs: list[list[str]]

    @property
    def chat_requests(self) -> int:
        """Lines that may become paid chat requests (not known local commands)."""
        return sum(not is_local(line) for run in self.runs for line in run)


@dataclass(frozen=True)
class RunResult:
    returncode: int | None
    stdout: str
    stderr: str


def is_local(line: str) -> bool:
    """Return whether the CLI answers this line locally, without a model."""
    words = line.split()
    return bool(words) and words[0] in LOCAL_COMMANDS


def load_scenarios(path: Path, only: str | None) -> list[Scenario]:
    data = json.loads(path.read_text(encoding="utf-8"))
    defaults = data.get("defaults", {})
    found = [
        Scenario(item["name"], {**defaults, **item.get("env", {})}, item["runs"])
        for item in data["scenarios"]
    ]
    return [s for s in found if only is None or s.name == only]


def scenario_env(scenario: Scenario, database: Path) -> dict[str, str]:
    """Process overrides for one scenario. The key is not among them."""
    per_turn = int(scenario.env.get("AGENT_MAX_MODEL_REQUESTS_PER_TURN", "4"))
    # Each chat line can add one rolling-summary request on top of its own.
    budget = scenario.chat_requests * (per_turn + 1)
    return {
        **scenario.env,
        "AGENT_DB_PATH": str(database),
        "AGENT_DAILY_MAX_REQUESTS": str(budget),
        "AGENT_DAILY_MAX_TOKENS": "0",
        "AGENT_SESSION_MAX_REQUESTS": "0",
        "AGENT_SESSION_MAX_TOKENS": "0",
        "AGENT_SAVE_FAILED_INPUT": "0",
    }


def user_ids(database: Path) -> dict[str, str]:
    """Map display names to generated user ids so later runs can switch users."""
    if not database.exists():
        return {}
    with sqlite3.connect(database) as connection:
        rows = connection.execute("SELECT display_name, user_id FROM users")
        return dict(rows.fetchall())


def fill_users(line: str, ids: dict[str, str]) -> str:
    return USER_PLACEHOLDER.sub(lambda m: ids.get(m.group(1), m.group(1)), line)


def redact(text: str) -> str:
    return SECRET_LIKE.sub("[redacted]", text)


def run_once(lines: list[str], overrides: dict[str, str]) -> RunResult:
    """Start the normal entry point, feed the lines and end with /exit."""
    env = {**os.environ, **overrides, "PYTHONUNBUFFERED": "1"}
    stdin = "\n".join([*lines, "/exit"]) + "\n"
    try:
        done = subprocess.run(
            [sys.executable, "-m", "robot_agent"],
            input=stdin,
            capture_output=True,
            text=True,
            encoding="utf-8",
            cwd=ROOT,
            env=env,
            timeout=RUN_TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        err = exc.stderr if isinstance(exc.stderr, str) else ""
        return RunResult(None, redact(out), redact(err) + "\n[run timed out]")
    return RunResult(done.returncode, redact(done.stdout), redact(done.stderr))


def saved_turns(database: Path) -> list[str]:
    """Render the persisted turns, which pair each user line with its reply."""
    if not database.exists():
        return []
    query = (
        "SELECT u.display_name, m.session_id, m.position, m.body FROM messages m "
        "JOIN sessions s ON s.session_id = m.session_id "
        "JOIN users u ON u.user_id = s.user_id "
        "ORDER BY s.created_at, m.session_id, m.position"
    )
    with sqlite3.connect(database) as connection:
        rows = connection.execute(query).fetchall()
    return [
        f"[{name} / {session[:8]} / turn {position}]\n{render_turn(body)}"
        for name, session, position, body in rows
    ]


def render_turn(body: str) -> str:
    lines = []
    for message in json.loads(body):
        for part in message.get("parts", []):
            lines.extend(render_part(part))
    return redact("\n".join(lines))


def render_part(part: dict) -> list[str]:
    kind = part.get("part_kind")
    if kind == "user-prompt":
        return [f"User: {part.get('content')}"]
    if kind == "text":
        return [f"Assistant: {part.get('content')}"]
    if kind == "tool-call":
        return [f"[tool call: {part.get('tool_name')}]"]
    if kind == "tool-return":
        return [f"[tool result: {part.get('content')}]"]
    return []


def format_run(index: int, lines: list[str], result: RunResult) -> str:
    sent = "\n".join(f"  > {line}" for line in lines)
    return (
        f"#### Run {index} (exit code: {result.returncode})\n"
        f"Lines sent:\n{sent}\n\nstdout:\n```\n{result.stdout.rstrip()}\n```\n\n"
        f"stderr:\n```\n{result.stderr.rstrip()}\n```\n"
    )


def provider_failed(result: RunResult) -> bool:
    return result.returncode is None or any(
        marker in result.stderr for marker in PROVIDER_FAILURES
    )


def run_scenario(scenario: Scenario, workdir: Path) -> tuple[str, bool]:
    """Run every process of one scenario. Return the report and a failure flag."""
    database = workdir / f"{scenario.name}.sqlite3"
    overrides = scenario_env(scenario, database)
    parts = [f"### {scenario.name}\n"]
    failed = False
    for index, lines in enumerate(scenario.runs, start=1):
        ids = user_ids(database)
        filled = [fill_users(line, ids) for line in lines]
        result = run_once(filled, overrides)
        parts.append(format_run(index, filled, result))
        if provider_failed(result):
            failed = True
            break
    turns = "\n\n".join(saved_turns(database)) or "(no saved turns)"
    parts.append(f"#### Saved turns\n```\n{turns}\n```\n")
    return "\n".join(parts), failed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--live", action="store_true", help="make paid requests")
    parser.add_argument("--max-requests", type=int, default=25)
    parser.add_argument("--only", help="run one scenario by name")
    parser.add_argument("--scenarios", type=Path, default=DEFAULT_SCENARIOS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    scenarios = load_scenarios(args.scenarios, args.only)
    needed = sum(s.chat_requests for s in scenarios)
    print(f"Scenarios: {len(scenarios)}; chat lines (paid): {needed}")
    if needed > args.max_requests:
        print(f"Refusing: {needed} exceeds --max-requests {args.max_requests}.")
        return 2
    if not args.live:
        print("Dry run. Add --live to make paid OpenAI requests.")
        return 0
    workdir = Path(tempfile.mkdtemp(prefix="robot-agent-eval-"))
    report = [f"# Eval transcript ({needed} chat lines max)\n"]
    status = 0
    for scenario in scenarios:
        text, failed = run_scenario(scenario, workdir)
        report.append(text)
        if failed:
            report.append("Stopped: a provider or configuration error occurred.\n")
            status = 1
            break
    path = workdir / "report.md"
    path.write_text("\n".join(report), encoding="utf-8")
    print(f"Report: {path}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
