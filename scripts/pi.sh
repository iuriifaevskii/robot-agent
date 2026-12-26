#!/usr/bin/env bash
# Run as the Pi account that owns this checkout.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
root=$(pwd -P)
python=.venv/bin/python
service=robot-agent.service
whisper=.venv/whisper.cpp
export PATH="$root/$whisper/build/bin:$root/.venv/bin:$HOME/.local/src/whisper.cpp/build/bin:$HOME/.local/bin:$PATH"
export AGENT_HANDS_FREE=1
export OPENBLAS_NUM_THREADS=1

fail() {
    echo "$*" >&2
    exit 1
}

install_python() {
    if [[ ! -e .venv ]]; then
        if command -v python3.12 >/dev/null; then
            python3.12 -m venv .venv
        else
            pipx run --spec uv uv venv --python 3.12 --seed .venv
        fi
    fi
    "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' ||
        fail "Move the incompatible .venv aside and rerun setup with Python 3.12."
    "$python" -m pip install -r requirements.txt -r requirements-duplex.txt -r requirements-mouth.txt
}

install_whisper() {
    if whisper-cli --help >/dev/null 2>&1; then
        return
    fi
    if [[ ! -d $whisper ]]; then
        local staging
        staging=$(mktemp -d .venv/whisper-build.XXXXXX)
        git clone --depth 1 --branch v1.9.6 https://github.com/ggml-org/whisper.cpp.git "$staging"
        mv -T "$staging" "$whisper"
    fi
    cmake -S "$whisper" -B "$whisper/build" -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=OFF
    cmake --build "$whisper/build" --target whisper-cli -j 2
    whisper-cli --help >/dev/null
}

download() {
    local file=".voice-models/$1"
    if [[ -s $file ]]; then
        return
    fi
    curl --fail --location --retry 3 --output "$file.part" "$2"
    [[ -s $file.part ]] || fail "Empty download for $file. Run setup again."
    mv -- "$file.part" "$file"
}

install_models() {
    local voice=uk_UA-ukrainian_tts-medium.onnx
    local voices=https://huggingface.co/rhasspy/piper-voices/resolve/main/uk/uk_UA/ukrainian_tts/medium
    local vad=446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4
    mkdir -p .voice-models
    download ggml-base.bin https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin
    download "$voice" "$voices/$voice"
    download "$voice.json" "$voices/$voice.json"
    download silero_vad.onnx "https://raw.githubusercontent.com/snakers4/silero-vad/$vad/src/silero_vad/data/silero_vad.onnx"
}

check_models() {
    [[ -x $python ]] || fail "Run scripts/pi.sh setup first."
    "$python" -m eval.voice_smoke --duplex
}

install_robot() {
    local camera=$1 controls=$2
    if [[ $camera != opencv ]] && ! command -v rpicam-vid >/dev/null; then
        sudo apt-get install -y rpicam-apps-lite
    fi
    bash scripts/setup-camera.sh --robot
    case "$controls" in
        default) CONTROL_PYTHON="$python" bash scripts/setup-controls.sh ;;
        custom) "$python" -m pip install -r requirements-controls.txt ;;
        none) return ;;
    esac || echo "Optional Vosk setup failed. Local Whisper remains available." >&2
}

setup() {
    [[ $EUID != 0 ]] || fail "Run setup as your normal Pi user, without sudo."
    [[ $(uname -s) == Linux && $(dpkg --print-architecture) == arm64 ]] ||
        fail "Use 64-bit Raspberry Pi OS."
    systemctl --user show -p Version >/dev/null ||
        fail "Sign in directly as the Pi user (SSH is fine) and run setup again."

    sudo apt-get update
    sudo apt-get install -y build-essential cmake git curl pipx python3-venv sox libsox-fmt-alsa \
        alsa-utils libportaudio2 pipewire-alsa wireplumber
    install_python
    install_whisper
    install_models
    if [[ ! -e .env ]]; then
        install -m 600 .env.example .env
    fi
    chmod 600 .env
    local plan mode camera controls groups=audio,dialout
    plan=$("$python" -m scripts.pi_setup)
    read -r mode camera controls <<< "$plan"
    if [[ $mode == robot ]]; then
        install_robot "$camera" "$controls"
        groups+=,video
    fi
    check_models

    local account unit_dir state
    account=$(id -un)
    # Allow the boot service to access hardware before an interactive login.
    sudo usermod -aG "$groups" "$account"
    sudo loginctl enable-linger "$account"
    unit_dir="$HOME/.config/systemd/user"
    state="$HOME/.local/share/robot-agent"
    mkdir -p "$unit_dir" "$state"
    ln -sfnT "$root" "$state/current"
    install -m 644 "scripts/$service" "$unit_dir/$service"
    systemctl --user daemon-reload
    systemctl --user enable "$service"
    systemctl --user restart "$service"
    echo "Boot service enabled. Run scripts/pi.sh check for audio and service status."
    echo "Reboot once to apply any new hardware group membership ($groups)."
}

check_audio() {
    local device info
    for device in @DEFAULT_AUDIO_SOURCE@ @DEFAULT_AUDIO_SINK@; do
        info=$(wpctl inspect "$device") || fail "Waiting for $device. Check wpctl status."
        if [[ $info == *auto_null* || $info == *Dummy-Driver* ]]; then
            fail "Waiting for a physical audio device. Check wpctl status."
        fi
    done
}

case "${1:-}" in
    setup) setup ;;
    check)
        systemctl --user show "$service" -p UnitFileState -p ActiveState -p SubState -p NRestarts
        wpctl status
        pid=$(systemctl --user show "$service" -p MainPID --value)
        "$python" -m scripts.check_audio "${pid:-0}"
        ls /dev/serial/by-id/ 2>/dev/null || echo "No USB serial ID found."
        for port in /dev/ttyAMA0 /dev/ttyAMA2 /dev/ttyAMA4; do
            if [[ -r $port && -w $port ]]; then
                echo "$port available to this account."
            else
                echo "$port absent or inaccessible (optional). See docs/esp32-eyes.md and docs/esp32-neck.md."
            fi
        done
        check_models
        check_audio
        systemctl --user is-active "$service"
        ;;
    run)
        exec "$python" -m robot_agent --pi
        ;;
    service)
        check_audio
        # Normal CLI output includes private transcripts. Keep it out of journald.
        exec "$python" -m robot_agent --pi >/dev/null 2>&1
        ;;
    *) fail "Usage: scripts/pi.sh {setup|check|run}" ;;
esac
