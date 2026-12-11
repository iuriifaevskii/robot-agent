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
