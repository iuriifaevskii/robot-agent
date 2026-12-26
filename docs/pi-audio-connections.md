# Raspberry Pi 5 audio connections

The Pi 5 supports USB audio and audio over micro-HDMI. The M.2 HAT+ carrying
the Hailo module uses PCIe, leaving the USB-A ports available. A USB headset or
USB mic and powered speakers are sufficient. A monitor with speakers can play
the response over HDMI. Select the desired capture and playback devices in the
OS before starting voice mode.

| Available hardware | Connection |
| --- | --- |
| USB headset | Plug it into a USB-A port and select it for input and output. |
| USB desktop mic with host playback, e.g. UGREEN CM564 / 90416 | Plug the mic into USB-A. Plug wired headphones or the AUX cable for active speakers into the mic's 3.5 mm audio output. |
| F&D satellites with the original powered subwoofer/amplifier | Plug the red and white satellite leads into the matching speaker outputs. Feed the amplifier's AUX/LINE IN from a USB audio output. Use a stereo 3.5 mm cable or a 3.5 mm to two-RCA cable to match that **input**. Verify the markings on the specific F&D unit. |
| Passive satellites without their amplifier | They require an amplifier matched to their impedance and power. A plug adapter alone cannot drive them. Headphones or powered computer speakers make the first test simpler. |

Some speakers use USB for power and 3.5 mm for the audio signal. Both
connections are needed for those models. The Pi 5 has no built-in 3.5 mm jack.
To check a Pi independently of the agent, install `alsa-utils`. List capture
and playback devices with `arecord -l` and `aplay -l`. With the intended OS
defaults selected, run the following in a temporary directory, say a short
phrase, and listen to the recording. The card names and numbers can differ
between input and output.

```bash
arecord -D default -t wav -f S16_LE -c 1 -r 16000 -d 5 mic-test.wav
aplay -D default mic-test.wav
```

For the lowest-cost audio test, use gear you already own or use the MacBook's
built-in devices first. [Voice setup](robot-agent-voice-pi5.md) · [Raspberry Pi audio](https://www.raspberrypi.com/documentation/computers/getting-started.html) · [M.2 AI Kit](https://www.raspberrypi.com/documentation/accessories/ai-kit.html)

## Local WebRTC echo cancellation on Pi 5

Use this optional route for a microphone and separate speakers. The agent sends
every hands-free prompt, reply and replay to one virtual speaker. PipeWire uses
that audio as a reference to remove the robot's voice from a paired microphone.
The physical microphone remains open so you can interrupt. This cannot filter
another person talking nearby. For a speakerphone that already cancels echo,
use the [device route](robot-agent-voice-pi5.md#6-hands-free-mode) instead.

Place the microphone high and facing the person, away from the fan. Try the
speakers low or in the base. Isolate their vibration from the microphone mount.
Keep the amplifier below audible distortion and lower input gain if speech
clips. A USB device with both microphone and host playback can simplify timing.

### Install once

Use 64-bit Raspberry Pi OS with PipeWire and WirePlumber. Run as the same
account that owns the boot service. Stop playback first. Restarting the user
audio server will briefly interrupt other applications.

```bash
systemctl --user stop robot-agent.service
sudo apt-get install pipewire-bin pipewire-pulse libasound2-plugins libspa-0.2-modules
wpctl status
wpctl inspect @DEFAULT_AUDIO_SOURCE@
wpctl inspect @DEFAULT_AUDIO_SINK@
```

If these defaults point elsewhere, inspect the intended physical devices by
their current IDs from `wpctl status`, e.g. `wpctl inspect 51`. Copy **node.name**
for each physical device. IDs can change on reboot. Ignore monitors and virtual
devices. From the repository root, create a user drop-in and edit it locally.

```bash
conf="${XDG_CONFIG_HOME:-$HOME/.config}/pipewire/pipewire.conf.d"
mkdir -p "$conf"
cp -n scripts/80-robot-aec.conf "$conf/"
nano "$conf/80-robot-aec.conf"
```

Replace `MIC_NODE_NAME` and `SPEAKER_NODE_NAME` inside the quotes with the two
physical names. Keep the four `robot_aec_*` names. Add the following to the
project's `.env` in place of any previous values.

```dotenv
AGENT_AUDIO_AEC=pipewire
AGENT_AUDIO_INPUT_DEVICE=robot_aec_source
AGENT_AUDIO_OUTPUT_DEVICE=robot_aec_sink
```

```bash
systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service
.venv/bin/python -m sounddevice
systemctl --user start robot-agent.service
./scripts/pi.sh check
```

Confirm that PortAudio lists a device named `pulse` with both input and output.
The agent selects the two virtual nodes for its process. Leave desktop defaults
on the physical devices. Startup checks the physical links and uses a short
silent output probe to verify that both actual robot streams reach the pair
before accepting speech. The built-in reference subtraction is bypassed.
Echo timing and confirmation checks still apply.

### Verify and troubleshoot

Run `./scripts/pi.sh check` again after a cold boot. It checks the service's
live microphone, active playback if present, and both links to the selected
hardware. While the robot is speaking, run `pw-link -l` from another terminal.
Confirm these four connections.

| From | To |
| --- | --- |
| Physical mic | `robot_aec_capture` |
| `robot_aec_source` | Robot recording stream |
| Robot playback stream | `robot_aec_sink` |
| `robot_aec_playback` | Physical speaker output |

For a missing link, check USB connections, the two physical names and
`systemctl --user status pipewire pipewire-pulse wireplumber`. A missing
`pulse` device calls for checking `libasound2-plugins` and the user
`pipewire-pulse` service. If the named hardware changed, update the drop-in
and restart audio and the agent. Avoid rerouting a running stream manually.
To see live errors, stop the boot service and use `./scripts/pi.sh run`.
Foreground mode can show private conversation text.

Compare with the local route at the same volume, distance and camera load.
Count pauses during 20 replies with no near-end speech, then repeat with fan
noise and clicks. Try 10 interruptions with «Стоп» and 10 new questions during
speech. Check the first word, time to silence, mouth stop and duplicate turns.
Verify a setup prompt cannot confirm itself and a fresh reply works. Repeat
after reconnecting USB. Record only aggregate results, CPU and peak memory.

### Revert

Stop the service, restore `AGENT_AUDIO_AEC=local` and clear both device names
in `.env`. Move the drop-in outside its directory and restart the services.

```bash
systemctl --user stop robot-agent.service
mv -i "${XDG_CONFIG_HOME:-$HOME/.config}/pipewire/pipewire.conf.d/80-robot-aec.conf" "$HOME/80-robot-aec.conf.disabled"
systemctl --user restart pipewire.service pipewire-pulse.service wireplumber.service
systemctl --user start robot-agent.service
```

[PipeWire echo cancellation](https://docs.pipewire.org/page_module_echo_cancel.html)
· [WirePlumber target policy](https://pipewire.pages.freedesktop.org/wireplumber/policies/linking.html)
