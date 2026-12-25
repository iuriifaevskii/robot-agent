# Drive the LED mouth with an ESP32-WROOM-32

The same sketch, [`firmware/robot_mouth`](../firmware/robot_mouth/robot_mouth.ino), runs on an **ESP32-WROOM-32 dev board** instead of the Arduino Uno R3. The board is chosen at build time, and it selects the pins. The host side does not change: the same `AGENT_MOUTH_PORT`, the same 115200-baud protocol, the same Mac USB and Pi 5 GPIO UART paths. For the Uno wiring, see [led-mouth.md](led-mouth.md). Pick one controller board for one mouth.

| Signal | Arduino Uno R3 | ESP32-WROOM-32 |
| --- | --- | --- |
| Logic level | 5 V | **3.3 V** (needs a 5 V buffer for the LEDs) |
| SPI clock → strip **CLK** | D13 | **GPIO18** (VSPI SCK) |
| SPI data → strip **DIN** | D11 | **GPIO23** (VSPI MOSI) |
| Chip select → strip **CS/LOAD** | D10 | **GPIO5** |
| USB serial from the Mac | USB bridge on D0/D1 (UART0) | USB bridge on GPIO1/GPIO3 (UART0) |
| Pi 5 GPIO UART (Pi TX → board RX) | D0, shared with USB, **buffer required** | **GPIO16 (RX2)**, own UART, direct 3.3 V wire |
| Both data sources connected | No, one at a time | **Yes**, the two ports are read independently |

For a separate eye ESP32, keep this board on UART0 and follow the
[dual UART diagram](esp32-eyes.md#7-connect-two-esp32-boards-to-pi-5).

## Signal path

```mermaid
flowchart TD
    mic["Microphone"] --> stt["Record and transcribe"]
    stt --> reply["Chat reply or local time"]
    reply --> wav["Piper reply.wav"]
    wav --> player["Voice output on Mac or Pi"]
    player --> speaker["Speaker"]
    player -->|"Volume over serial"| esp["ESP32"]
    esp -->|"SPI 3.3 V"| buf["74AHCT125 buffer"]
    buf -->|"SPI 5 V"| mouth["32 × 16 LEDs"]
```

## 1. What to buy and check

- An **ESP32-WROOM-32 dev board** with a USB-UART bridge (CP2102 or CH340), for example ESP32 DevKitC or a 30/38-pin "ESP32 Dev Module". A bare module needs its own programmer.
- Two four-in-one **MAX7219 8×8 strips** (FC-16), a regulated **5 V / 3 A** supply for them, and jumper wires.
- One **SN74AHCT125N** (14-pin DIP) and a 100 nF ceramic capacitor. The MAX7219 needs a logic high of about 0.7 × VDD (3.5 V at 5 V). A 3.3 V ESP32 is below that. A short direct wire sometimes works on the bench, but it is out of spec and can flicker. Use the buffer for a permanent build.
- A **USB data cable** (not charge-only). A breadboard helps for the buffer.

## 2. Wire it once

Disconnect all power while wiring. Face the LEDs toward you. Put four tiles across the top with **IN on the left**, and rotate the lower strip so its **IN is on the right**, exactly as in [the Uno guide](led-mouth.md#1-wire-the-displays-once). Read the printed pin names on both strips; the order can look reversed.

### 2.1 ESP32 to the 5 V buffer

The three SPI signals go through channels 1–3 of the buffer. Match buffer pin 1 to the notch/dot in the [TI top-view drawing](https://www.ti.com/lit/ds/symlink/sn74ahct125.pdf).

| From | To |
| --- | --- |
| ESP32 **GPIO23** | Buffer pin **2** (1A) |
| ESP32 **GPIO18** | Buffer pin **5** (2A) |
| ESP32 **GPIO5** | Buffer pin **9** (3A) |
| ESP32 **5V / VIN** pin (USB 5 V) | Buffer pin **14** (VCC) |
| ESP32 **GND** | Buffer pin **7** (GND) |
| Buffer pins **1, 4, 10** (enables of channels 1–3) | GND |
| Buffer pin **13** (unused enable) | 5 V |
| Buffer pin **12** (unused input) | GND |
| 100 nF capacitor | Between pins **14** and **7**, close to the chip |

Leave buffer output pin **11** unconnected.

### 2.2 Buffer to the strips and the supply

| From | To |
| --- | --- |
| Buffer pin **3** (1Y) | Top strip **IN · DIN** |
| Buffer pin **6** (2Y) | Top strip **IN · CLK** |
| Buffer pin **8** (3Y) | Top strip **IN · CS/LOAD** |
| Top strip **OUT · DOUT** | Bottom strip **IN · DIN** |
| Top strip **OUT · CLK, CS** | Bottom strip **IN · CLK, CS** respectively |
| Display supply **+5 V** | **VCC** on both strips, in parallel |
| Display supply **GND** | **GND** on both strips **and ESP32 GND** |

The last **DOUT** is unused. Keep the display supply's **+5 V** away from the ESP32 3V3, 5V/VIN and Pi power pins. Only the grounds are shared. Never connect any 5 V signal to an ESP32 GPIO: its pins are **not 5 V tolerant**.

```mermaid
flowchart TD
    mac["Mac USB data cable"] --> esp["ESP32 USB socket"]
    esp -->|"GPIO23 data · GPIO18 clock · GPIO5 select"| buf["74AHCT125 buffer, 5 V"]
    buf --> top["Top strip IN"]
    top -->|"OUT to IN"| bottom["Bottom strip"]
    supply["External 5 V supply"] --> top
    supply --> bottom
    gnd["Common GND"] --- esp
    gnd --- supply
```

## 3. Flash the ESP32 and test tile order on the Mac

1. Plug the **USB data cable** from the Mac to the ESP32 and power the displays. Install the [CP210x](https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers) or CH340 driver if no port appears. `ls /dev/cu.*` should list something like `/dev/cu.usbserial-0001`, `/dev/cu.SLAB_USBtoUART` or `/dev/cu.wchusbserial…`.
2. In Arduino IDE open **Settings → Additional boards manager URLs** and add `https://espressif.github.io/arduino-esp32/package_esp32_index.json`. In **Boards Manager** install **esp32 by Espressif Systems**. The build was checked with core **3.3.13** and **2.0.17**.
3. Open [the sketch](../firmware/robot_mouth/robot_mouth.ino). Select **ESP32 Arduino → ESP32 Dev Module** and the board's port. Click **Upload**. If the log stalls at `Connecting........`, hold the **BOOT** button until it starts, or set **Upload Speed** to 115200.
4. At startup look for a horizontal line one LED row below the seam. In Serial Monitor, select **115200 baud** and **Newline**. The ROM boot text at reset is normal noise. Send `T`. An upright **F** should visit tiles left to right on the top, then left to right on the bottom. Send `S` to return to rest.
5. If the order is reversed on one strip, adjust its `INPUT_AT_LEFT`. If an F is mirrored or sideways, adjust that strip's `MIRROR_X`, `MIRROR_Y` or `SWAP_AXES` at the top of the sketch and upload again. These tile settings are shared with the Uno build. Close Serial Monitor before opening the agent.

Optional command-line upload from the repository root:

```bash
arduino-cli config add board_manager.additional_urls https://espressif.github.io/arduino-esp32/package_esp32_index.json
arduino-cli core update-index
arduino-cli core install esp32:esp32@3.3.13
arduino-cli board list
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/robot_mouth
arduino-cli upload -p /dev/cu.usbserial-0001 --fqbn esp32:esp32:esp32 firmware/robot_mouth
```

Replace the example port with the one listed for your board.

Optional PlatformIO: open the `firmware/robot_mouth` folder and run **Upload** for the `esp32` environment, or `pio run -e esp32 -t upload`. Use `pio run -e uno -t upload` for the Uno. The sketch never writes to Serial, so Monitor shows only the ESP32 boot text and your own echoed input. Stop Monitor with `Ctrl+C` before starting the agent.

## 4. Talk to the agent on the Mac

Use the venv where you already run voice mode. If voice has not been set up on this computer, complete the [voice setup](robot-agent-voice-pi5.md) first. From the repository root:

```bash
source .venv/bin/activate
python -m pip install -r requirements-mouth.txt
python -m serial.tools.list_ports -v
AGENT_MOUTH_PORT=/dev/cu.usbserial-0001 python -m robot_agent --voice
```

Substitute the exact port you found. You can save it as `AGENT_MOUTH_PORT` in the project `.env`. Opening the port resets most ESP32 boards through the USB bridge's DTR/RTS lines, so the agent waits 2 s for the boot before the first recording. Close Serial Monitor, PlatformIO Monitor and Arduino IDE first.

Press **Enter**, say **«Котра година?»**, then pause. The mouth stays flat while you speak, ripples with the answer and settles in the pauses. Type `/replay` to hear and see the reply again. The protocol and recovery behavior are in [led-mouth.md](led-mouth.md#wire-protocol-and-recovery).

## 5. Use the same ESP32 with the Pi 5 GPIO UART

Disconnect the Mac. Power the ESP32 from a separate 5 V USB supply (**power only**), and power the Pi normally. Keep the display wiring from step 2. Both devices use 3.3 V logic, so the data wire needs no buffer and the ESP32 keeps its own UART: GPIO16 (RX2) is separate from the USB bridge.

| From | To |
| --- | --- |
| Pi **physical pin 8**, BCM **GPIO14 / TXD0** | ESP32 **GPIO16 (RX2)** |
| Pi **physical pin 6 / GND** | ESP32 **GND**, which is common with the display supply GND |

```mermaid
flowchart TD
    tx["Pi header pin 8 · GPIO14 TX"] -->|"3.3 V, direct"| rx["ESP32 GPIO16 · RX2"]
    rx --> esp["ESP32 → buffer → LED strips"]
    ground["Pi pin 6 · GND"] --- common["ESP32 and display GND"]
```

Leave ESP32 **GPIO17 (TX2)** and Pi **pin 10/GPIO15 (RX)** unconnected. The protocol needs only Pi TX and a common ground. Never connect a Pi 5 V pin to the ESP32 or its data pin. Power the ESP32 before or together with the Pi, so the Pi's TX line does not drive an unpowered chip. An optional 1 kΩ resistor in series on the data wire adds protection.

Enable UART0 on the Pi and run the file-only check from [the Uno guide](led-mouth.md#enable-uart0-on-the-40-pin-header). The steps are identical. The same `AGENT_MOUTH_PORT=/dev/ttyAMA0` applies. GPIO UART is one-way and has no acknowledgement. The ESP32 times out locally after 200 ms without input and recovers when the signal returns.

If you would rather use a Pi USB port, plug the ESP32's USB cable into the Pi. It appears as `/dev/ttyUSB0` and works with `AGENT_MOUTH_PORT=/dev/ttyUSB0`, which needs no GPIO wires.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| No `/dev/cu.*` port | Charge-only cable, or the CP210x/CH340 driver is missing |
| Upload stops at `Connecting...` | Hold BOOT, or lower Upload Speed; close any program using the port |
| Nothing lights, supply is on | Common GND between ESP32, buffer and display supply; buffer pin 14 gets 5 V; enables 1, 4, 10 on GND |
| Random dots or flicker | Add the 100 nF capacitor, use shorter wires, check supply current; the sketch reconfigures the chips about once per second |
| The agent finishes the reply but the mouth is flat | Wrong `AGENT_MOUTH_PORT`; another program holds the port; Pi TX goes to **GPIO16**, not GPIO17 |
| ESP32 prints `waiting for download` after the port opens | The auto-reset sequence caught GPIO0 low. Press **EN** once, or reconnect USB. Close monitors before the agent starts |
| An F is sideways or mirrored | Adjust the tile settings at the top of the sketch, one setting at a time |

The firmware was compiled for the ESP32 Dev Module with Arduino core 3.3.13 and 2.0.17 and exercised in a host simulation. The wiring above was not tested on hardware. Confirm pin names against your own board's silkscreen.

References: [MAX7219 datasheet](https://www.analog.com/media/en/technical-documentation/data-sheets/MAX7219-MAX7221.pdf) · [ESP32 DevKitC pinout](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/hw-reference/esp32/get-started-devkitc.html) · [arduino-esp32 installation](https://docs.espressif.com/projects/arduino-esp32/en/latest/installing.html) · [Raspberry Pi GPIO and UARTs](https://www.raspberrypi.com/documentation/computers/configuration.html#configure-uarts)
