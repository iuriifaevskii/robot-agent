"""Exercise Pi setup and service entry points with local stand-ins only."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@unittest.skipUnless(sys.platform == "linux", "Pi installer uses GNU coreutils")
class PiLauncherTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.repo = self.home / "robot agent"
        shutil.copytree(SCRIPTS, self.repo / "scripts")
        self.bin = self.home / "bin"
        self.bin.mkdir()
        self.log = self.home / "calls"
        self.env = {
            "HOME": str(self.home),
            "PATH": f"{self.bin}:/usr/bin:/bin",
            "TEST_PYTHON": sys.executable,
            "PYTHONPATH": str(SCRIPTS.parent),
        }
        self.stub("sudo", "exit 0")
        self.stub("systemctl", "exit 0")
        self.stub("uname", "echo Linux")
        self.stub("dpkg", "echo arm64")
        self.stub("wpctl", "echo usb")
        self.stub("whisper-cli", "exit 0")
        self.stub("curl", 'echo model > "${@: -2:1}"')
        self.stub(
            "python3.12",
            'mkdir -p .venv/bin\ncp "$HOME/bin/fake-python" .venv/bin/python',
        )
        self.stub(
            "fake-python",
            'if [[ $* == "-m scripts.pi_setup" ]]; then exec "$TEST_PYTHON" "$@"; fi\n'
            'if [[ $1 == - && $2 == .vision-models/* ]]; then exit "${CAMERA:-0}"; fi\n'
            'if [[ "$*" == - ]]; then exit "${CONTROLS:-0}"; fi\n'
            'echo "$PWD $AGENT_HANDS_FREE" >> "$HOME/calls"\n'
            'echo private >&2\necho private\nexit "${RESULT:-0}"',
        )
        (self.repo / ".env.example").write_text("AGENT_HANDS_FREE=0\n")

    def stub(self, name, body):
        path = self.bin / name
        path.write_text('#!/bin/bash\necho "$0 $*" >> "$HOME/calls"\n' + body + "\n")
        path.chmod(0o755)

    def launch(self, command, **env):
        return subprocess.run(
            ["bash", self.repo / "scripts/pi.sh", command],
            cwd=self.home,
            env=self.env | env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )

    @unittest.skipIf(os.geteuid() == 0, "Installer requires a regular user")
    def test_setup_retries_and_preserves_configuration_and_data(self):
        self.stub("curl", 'echo partial > "$6"\nexit 22')
        self.assertNotEqual(self.launch("setup").returncode, 0)
        model = self.repo / ".voice-models/ggml-base.bin"
        self.assertFalse(model.exists())
        self.assertNotIn("enable robot-agent", self.log.read_text())
        self.stub("curl", 'echo model > "$6"')
        result = self.launch("setup")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(model.read_text(), "model\n")
        config = self.repo / ".env"
        self.assertEqual(config.stat().st_mode & 0o777, 0o600)
        config.write_text("AGENT_MOUTH_PORT=/dev/serial/by-id/uno\n")
        database = self.repo / "robot-agent.sqlite3"
        database.write_bytes(b"stored turns")
        self.stub("curl", "exit 1")
        result = self.launch("setup")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("by-id/uno", config.read_text())
        self.assertEqual(database.read_bytes(), b"stored turns")
        link = self.home / ".local/share/robot-agent/current"
        self.assertEqual(link.resolve(), self.repo)
        calls = self.log.read_text()
        self.assertIn("loginctl enable-linger", calls)
        self.assertIn("enable robot-agent.service", calls)
        self.assertIn("restart robot-agent.service", calls)
        result = self.launch("check")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text()
        self.assertIn("/dev/ttyAMA0", result.stdout)
        self.assertIn("/dev/ttyAMA2", result.stdout)
        self.assertIn("/dev/ttyAMA4", result.stdout)
        self.assertIn("wpctl status", calls)
        self.assertIn("-m scripts.check_audio", calls)
        self.assertIn("eval.voice_smoke --duplex", calls)
        self.assertNotIn("-m robot_agent", calls)
        self.assertNotIn("requirements-pi-camera", calls)
        self.assertNotIn("requirements-controls", calls)
        self.assertNotIn("rpicam", calls)

    @unittest.skipIf(os.geteuid() == 0, "Installer requires a regular user")
    def test_robot_setup_requires_verified_camera_but_controls_are_optional(self):
        (self.repo / ".env").write_text(
            "export AGENT_MODE='robot' # use the agent venv\n"
            'AGENT_STT_PROVIDER="OpenAI"\n'
            "UNUSED=$(touch unsafe)\n"
        )
        self.assertNotEqual(self.launch("setup", CAMERA="1").returncode, 0)
        self.assertNotIn("enable robot-agent", self.log.read_text())
        self.assertFalse(list((self.repo / ".vision-models").glob("*.onnx")))
        result = self.launch("setup", CONTROLS="1")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse((self.repo / "unsafe").exists())
        self.assertIn("Whisper", result.stderr)
        calls = self.log.read_text()
        self.assertIn("apt-get install -y rpicam-apps-lite", calls)
        self.assertIn("usermod -aG audio,dialout,video", calls)
        self.assertIn("requirements-pi-camera.txt", calls)
        self.assertNotIn(".venv-camera", calls)
        self.assertIn(
            ".venv/bin/python -m pip install -r requirements-controls.txt", calls
        )
        self.assertIn("restart robot-agent.service", calls)
        self.assertEqual(len(list((self.repo / ".vision-models").glob("*.onnx"))), 2)

    @unittest.skipIf(os.geteuid() == 0, "Installer requires a regular user")
    def test_local_robot_installs_controls_unless_disabled(self):
        (self.repo / ".env").write_text("AGENT_MODE=robot\nAGENT_STT_PROVIDER=local\n")
        for enabled in ("1", "0"):
            self.log.write_text("")
            result = self.launch("setup", AGENT_LOCAL_CONTROLS=enabled)
            self.assertEqual(result.returncode, 0, result.stderr)
            installed = "requirements-controls" in self.log.read_text()
            self.assertEqual(installed, enabled == "1")

    @unittest.skipIf(os.geteuid() == 0, "Installer requires a regular user")
    def test_usb_setup_respects_custom_controls_and_reuses_camera_models(self):
        (self.repo / ".env").write_text(
            "AGENT_MODE=robot\nAGENT_CAMERA_BACKEND=opencv\n"
            "AGENT_STT_PROVIDER=elevenlabs\nAGENT_CONTROLS_MODEL='my model'\n"
        )
        result = self.launch("setup")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text()
        self.assertIn(
            ".venv/bin/python -m pip install -r requirements-controls.txt", calls
        )
        self.assertNotIn(".venv/bin/python -\n", calls)
        self.assertNotIn("rpicam", calls)
        self.log.write_text("")
        self.stub("curl", "exit 1")
        self.stub("rpicam-vid", "exit 1")
        result = self.launch(
            "setup", AGENT_CAMERA_BACKEND="rpicam", AGENT_STT_LANGUAGE="en"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.log.read_text()
        self.assertNotIn("requirements-controls", calls)
        self.assertNotIn("rpicam-apps", calls)
        self.assertNotIn("/bin/curl ", calls)

    def test_service_waits_for_audio_and_preserves_exit_status(self):
        runtime = self.repo / ".venv/bin"
        runtime.mkdir(parents=True)
        shutil.copy(self.bin / "fake-python", runtime / "python")
        self.stub("wpctl", "echo auto_null")
        self.assertNotEqual(self.launch("service").returncode, 0)
        self.assertNotIn("-m robot_agent", self.log.read_text())
        self.stub("wpctl", "echo usb")
        for status in (1, 0):
            result = self.launch("service", RESULT=str(status))
            self.assertEqual(result.returncode, status)
            self.assertEqual(result.stdout + result.stderr, "")
        calls = self.log.read_text()
        self.assertIn(f"{self.repo} 1", calls)
        self.assertEqual(calls.count("-m robot_agent --pi"), 2)
        self.assertNotIn("sudo", calls)
        self.assertNotIn("curl", calls)
        unit = (SCRIPTS / "robot-agent.service").read_text()
        self.assertIn("Restart=on-failure", unit)
        self.assertIn("RestartSec=15s", unit)
        self.assertIn("WantedBy=default.target", unit)

    def test_foreground_leaves_mode_selection_to_python(self):
        runtime = self.repo / ".venv/bin"
        runtime.mkdir(parents=True)
        shutil.copy(self.bin / "fake-python", runtime / "python")
        (self.repo / ".env").write_text("AGENT_MODE=robot\nexit 10\n")
        result = self.launch("run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("-m robot_agent --pi", self.log.read_text())
