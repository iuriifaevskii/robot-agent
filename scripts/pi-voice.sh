#!/usr/bin/env bash
# Shared by Pi setup and ARM64 CI after creating the project venv.
set -euo pipefail
cd -- "$(dirname -- "$0")/.."
whisper=.venv/whisper.cpp
export PATH="$PWD/$whisper/build/bin:$PATH"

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
    if [[ ! -s $file.part ]]; then
        echo "Empty download for $file. Run setup again." >&2
        return 1
    fi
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

install_whisper
install_models
