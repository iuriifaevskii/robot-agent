# Speak with a 32×16 LED mouth

> Using an ESP32-WROOM-32 instead of the Uno? The same sketch supports it with different pins. Follow [esp32-mouth.md](esp32-mouth.md) for wiring and flashing. The rest of this guide applies to both boards.

One Arduino Uno R3 sketch drives two four-in-one MAX7219 strips. Start with the Mac's microphone, speakers and one USB data cable to the Uno. On the Pi 5, use the same sketch with a one-way GPIO UART. Each host keeps its own microphone and speaker.

## Signal path

```mermaid
flowchart TD
    mic["Microphone"] --> stt["Record and transcribe"]
    stt --> reply["Chat reply or local time"]
    reply --> wav["Piper reply.wav"]
    wav --> player["Voice output on Mac or Pi"]
    player --> speaker["Speaker"]
    player -->|"Volume over serial"| uno["Uno R3"]
    uno -->|"SPI"| mouth["32 × 16 LEDs"]
```

For a fixed-rate or stereo-only speaker, the player can use SoX to convert the reply to the device format before playback. The player measures RMS over 25 ms of outgoing speech, mapping −45 to −12 dBFS onto 0–255. It sends each level at the output time reported by PortAudio. The Uno redraws at about 30 frames/s. The ends of the line stay anchored. Loud syllables move the middle farther and pauses flatten it. Recording, Whisper, waiting for the agent and synthesizing the WAV leave the mouth at rest. Timing depends on the speaker and its driver. Start with built-in or wired speakers for the bench test.

## 1. Wire the displays once

This pinout is for a **5 V Arduino Uno R3 (ATmega328P)** and **MAX7219-compatible monochrome 8×8 modules**. Confirm the driver marking or board listing. Disconnect power while wiring. Face the LEDs toward you. Put four tiles across the top with **IN on the left** and rotate the lower strip so its **IN is on the right**. Read the printed pin names on both strips. The order can look reversed.

| From | To |
| --- | --- |
| Uno **D11** (COPI/MOSI) | Top strip **IN · DIN** |
| Uno **D13** (SCK) | Top strip **IN · CLK** |
| Uno **D10** | Top strip **IN · CS/LOAD** |
| Top strip **OUT · DOUT** | Bottom strip **IN · DIN** |
| Top strip **OUT · CLK, CS** | Bottom strip **IN · CLK, CS** respectively |
| Regulated display supply **+5 V** | **VCC** on both strips, in parallel |
| Display supply **GND** | **GND** on both strips and **Uno GND** |

The jumper in the two-strip arrangement can stay if its labels match the table. The last **DOUT** is unused. A regulated **5 V / 3 A** display supply is a practical starting point for eight drivers. Actual current depends on the boards and brightness. Power the logic board separately as described below. Keep the display supply's **+5 V** separate from the Uno and Pi power pins. All grounds share a reference. [MAX7219 datasheet](https://www.analog.com/media/en/technical-documentation/data-sheets/MAX7219-MAX7221.pdf) · [Uno R3 pinout](https://docs.arduino.cc/resources/pinouts/A000066-full-pinout.pdf) · [FC-16 tile orientation](https://majicdesigns.github.io/MD_MAX72XX/page_f_c16.html)

## 2. Flash the Uno and test tile order on the Mac

```mermaid
flowchart TD
    mac["Mac USB data cable"] --> uno["Uno R3 USB socket"]
    uno -->|"D11 data · D13 clock · D10 select"| top["Top strip IN"]
    top -->|"OUT to IN"| bottom["Bottom strip"]
    supply["External 5 V supply"] --> top
    supply --> bottom
```

1. Disconnect the Pi UART jumper from Uno **D0/RX** before uploading or using the Mac. Leave **D0/D1** free in USB mode. The Uno's USB bridge shares the hardware UART.
2. Plug a **USB data cable** from Mac to Uno, power the displays, and open [the standalone sketch](../firmware/robot_mouth/robot_mouth.ino) in Arduino IDE. Select **Arduino AVR Boards → Arduino Uno** and the board's USB port. Click **Upload**. The board package supplies SPI.
3. At startup look for a horizontal line one LED row below the seam. In Serial Monitor, select **115200 baud** and **Newline**. Send `T`. An upright **F** should visit tiles left to right on the top, then left to right on the bottom. Send `S` to return to rest.
4. If the order is reversed on one strip, adjust its `INPUT_AT_LEFT`. If an F is mirrored or sideways, adjust that strip's `MIRROR_X`, `MIRROR_Y` or `SWAP_AXES` at the top of the sketch and upload again. Close Serial Monitor before opening the agent.

Optional command-line upload from the repository root, with the Arduino CLI installed:

```bash
arduino-cli core update-index
arduino-cli core install arduino:avr@1.8.6
arduino-cli board list
arduino-cli compile --fqbn arduino:avr:uno firmware/robot_mouth
arduino-cli upload -p /dev/cu.usbmodem101 --fqbn arduino:avr:uno firmware/robot_mouth
```

Replace the example port with the one listed for your board. [Arduino CLI guide](https://arduino.github.io/arduino-cli/latest/getting-started/) · [Uno USB/UART schematic](https://docs.arduino.cc/resources/schematics/A000066-schematics.pdf)

Optional PlatformIO (VS Code) upload: open the `firmware/robot_mouth` folder, which contains `platformio.ini`, then run **Upload** for the `uno` environment or `pio run -e uno -t upload`. The config uses `-V -u` because some CH340 clones leave programming mode before avrdude can verify flash. In **Monitor**, type `T` or `S` and press Enter; typed text is echoed locally and the result is visible only on the LED strips, because the sketch never writes to Serial. Opening Monitor resets the Uno, so wait about 2 s before the first command. Stop Monitor with `Ctrl+C` after editing `platformio.ini` and before starting the agent.

## 3. Talk to the agent on the Mac

Use the venv where you already run voice mode. If voice has not been set up on this computer, complete the [voice setup](robot-agent-voice-pi5.md) first. Run from the repository root:

```bash
source .venv/bin/activate
python -m pip install -r requirements-mouth.txt
python -m serial.tools.list_ports -v
AGENT_MOUTH_PORT=/dev/cu.usbmodem101 python -m robot_agent --voice
```

Substitute the exact `/dev/cu.usbmodem…` or `/dev/cu.usbserial…` shown for the Uno. You can save that value as `AGENT_MOUTH_PORT` in this Mac's project `.env`. Opening USB resets the Uno, so the agent waits for it to boot before the first recording and after any reopen. Close the PlatformIO monitor and the Arduino IDE first: a second program opening the port resets the board mid-reply. Leave the setting empty for ordinary SoX playback.

Press **Enter**, say **«Котра година?»**, then pause. The mouth should stay flat during your question, ripple with the robot's answer and settle in the pauses. This exact recognized question uses the local clock and needs no OpenAI request. Type `/replay` to hear and see the same reply again. Ctrl+C during playback stops audio and returns the mouth to rest. [Port discovery](https://pyserial.readthedocs.io/en/latest/tools.html) · [Playback timing](https://python-sounddevice.readthedocs.io/en/0.5.3/api/streams.html)

## 4. Move the same Uno to Pi 5 GPIO UART

Disconnect the Mac USB data cable. Power the Uno through its USB socket from a separate 5 V USB supply with **power only**. Power the Pi normally. Keep the display wiring and supply from step 1. The Pi-to-Uno data path uses GPIO and consumes no Pi USB port.

Use a **SN74AHCT125N, 14-pin DIP**, powered from the Uno's 5 V logic rail, as a one-way 3.3 V to 5 V buffer. Match pin 1 to the notch/dot in the TI top-view drawing. The Pi never receives a 5 V signal.

```mermaid
flowchart TD
    tx["Pi header pin 8 · GPIO14 TX"] --> input["74AHCT125N pin 2 · 1A"]
    input --> output["Buffer pin 3 · 1Y"]
    output --> rx["Uno D0 · RX"]
    rx --> spi["Uno SPI to the two LED strips"]
    ground["Pi pin 6 · GND"] --- common["Uno, buffer and display grounds"]
```

| From | To |
| --- | --- |
| Pi **physical pin 8**, BCM **GPIO14 / TXD0** | Buffer **pin 2 / 1A** |
| Buffer **pin 3 / 1Y** | Uno **D0 / RX** (removable jumper) |
| Pi **physical pin 6 / GND** | Uno GND and display supply GND |
| Uno **5V** logic rail | Buffer **14 / VCC** |
| Common GND | Buffer **7 / GND** and **1 / 1OE** (enables channel 1) |
| Buffer pins **4, 10, 13** (unused enables) | Uno **5V** (disables the unused outputs) |
| Buffer pins **5, 9, 12** (unused inputs) | Common GND |
| 100 nF ceramic capacitor | Between pins **14** and **7**, close to the buffer |

Leave buffer outputs **6, 8, 11**, Uno **D1/TX**, and Pi **pin 10/GPIO15 (RX)** unconnected. The protocol needs only Pi TX and common ground. Keep the two 5 V supply rails separate and **never connect Uno TX/5 V to a Pi GPIO**. To return to Mac USB or flash the sketch again, disconnect the **pin 3 → D0** jumper first. [TI buffer pinout](https://www.ti.com/lit/ds/symlink/sn74ahct125.pdf) · [Raspberry Pi GPIO and UARTs](https://www.raspberrypi.com/documentation/computers/configuration.html#configure-uarts)

### Enable UART0 on the 40-pin header

1. On current Raspberry Pi OS edit `/boot/firmware/config.txt` with `sudoedit /boot/firmware/config.txt`. In a section applying to Pi 5 (for example `[all]`), add `dtoverlay=uart0-pi5` once. This selects **UART0 on GPIO14/15**. Leave hardware flow control off.
2. Give that port to the agent. If a login shell uses it, disable the serial login shell under **sudo raspi-config → Interface Options → Serial Port**, keeping hardware serial enabled. Verify there is no `console=ttyAMA0,...` on the kernel command line, or `console=serial0,...` if that alias resolves to UART0. Remove only a conflicting serial console entry from `/boot/firmware/cmdline.txt`, keeping the file on one line. Keep a regular terminal or SSH session available.
3. Reboot. Run the checks below. GPIO14 should show a UART TX function and `/dev/ttyAMA0` should exist. On Pi 5, `/dev/serial0` often points to the separate debug header (`ttyAMA10`). Use the header UART explicitly.
4. If the device is owned by `dialout` and your user lacks access, run `sudo usermod -aG dialout "$USER"`, then log out and back in. Install PortAudio on Pi OS with `sudo apt install libportaudio2`.

```bash
pinctrl get 14
ls -l /dev/ttyAMA0
readlink -f /dev/serial0
cat /proc/cmdline
source .venv/bin/activate
python -m pip install -r requirements-mouth.txt
```

Check the Pi UART before speaking. The Uno should already be powered and out of its bootloader. This shows the F on all eight tiles, then restores the line:

```bash
python - <<'PY'
import time
import serial

with serial.Serial("/dev/ttyAMA0", 115200, write_timeout=0.1) as port:
    port.write(b"T\n")
    time.sleep(5.3)
    port.write(b"S\n")
PY
AGENT_MOUTH_PORT=/dev/ttyAMA0 python -m robot_agent --voice
```

Use the same spoken time and replay checks as on the Mac. [Pi 5 UART0 overlay](https://github.com/raspberrypi/firmware/blob/master/boot/overlays/README) · [Pi UART device names](https://www.raspberrypi.com/documentation/computers/configuration.html#linux-device-names)

## Wire protocol and recovery

| Host writes, ASCII at 115200 baud / 8N1 | Uno action |
| --- | --- |
| `0\n` … `255\n`, every 25 ms during playback | Set wave height; quiet samples gradually flatten the line |
| `S\n` | Return to the flat line on the next display frame (about 33 ms) |
| `T\n` | Cycle the upright F until a stop or a new speech level |
| Speech updates missing for 200 ms | Return to rest on the next frame |

The Uno and ESP32 forget incomplete input after 200 ms on that port.
An `S` followed by a newline can end a partial level immediately. During
playback the agent prefixes each update and stop with `!\n` in the same write.
This invalidates any unfinished number, even if the UART silently lost the
end of a packet. The original plain commands still work in Serial Monitor.

A final partial audio window is included. A lost serial link cannot block the audio callback. If the Uno is unplugged while the robot speaks, the reply finishes once. After a USB disconnection, the next reply reopens the port (with a 2 s boot wait) or, if that fails, uses ordinary voice. A single slow serial write only skips one level. The firmware also rewrites the MAX7219 configuration about once per second to recover from power glitches. GPIO UART is one-way and has no acknowledgement. Removing its signal wire does not close the Pi device. The Uno times out locally, and new levels can reach it again when the link is restored. If PortAudio or the port cannot be opened before playback, the agent reports the problem and uses ordinary voice. A playback error after sound starts requires explicit `/replay`.
