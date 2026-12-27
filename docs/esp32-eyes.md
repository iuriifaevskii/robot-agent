# Two GC9A01 eyes and an independent LED mouth

Use two classic ESP32-WROOM-32 development boards. The **eye ESP32** draws
both eyes from expression and gaze messages. The **mouth ESP32** follows
the playback volume. Each board has its own firmware and serial port.

| Board | Sketch | Mac | Pi 5 header |
| --- | --- | --- | --- |
| Eyes | [robot_eyes](../firmware/robot_eyes/robot_eyes.ino) | USB data cable A | UART2, `/dev/ttyAMA2` |
| Mouth | [robot_mouth](../firmware/robot_mouth/robot_mouth.ino) | USB data cable B | UART0, `/dev/ttyAMA0` |

Start with the [power checks](#3-check-power-without-firmware). If you already
wired the eyes, [flash the eye board](#5-flash-the-eye-esp32-on-mac), then
try [both boards on Mac](#6-test-both-boards-on-mac) or
[the two Pi 5 UARTs](#7-connect-two-esp32-boards-to-pi-5).
Keep the [mouth wiring and 5 V LED buffer](esp32-mouth.md) on its own board.
The optional [two-axis neck](esp32-neck.md) uses a third ESP32 on UART4.
Directed gaze uses the existing eye wire and the same head-mounted camera,
even with `AGENT_NECK_PORT=` empty. Reflash the **eye** board to enable it.
Older eye firmware ignores gaze lines and still displays expressions.

**Hardware validation is pending.** Verify module voltage, polarity and pin
labels on your boards before applying power.

## 1. Check the parts before connecting power

- Two round 240×240 GC9A01 four-wire SPI modules with seven header pins.
  Read the labels on **each** board and confirm with the supplier that the
  module accepts **3.3 V on VCC and 3.3 V logic**. The controller marking
  alone cannot establish the module voltage, pin order or backlight current.
  **Stop if either board is unidentified or its labels differ from the table.**
- One classic ESP32-WROOM-32 development board with USB-to-serial, such as
  the ESP32-DevKitC V4, and one USB **data** cable. Check the GPIO labels
  against the board pinout. ESP32-C3 and S3 boards need their own pin review.
- A regulated 5 V DC source and one step-down converter rated for **5 V input
  and 3.3 V output**. Prefer a fixed output. Choose continuous capacity above
  the sum of both modules' maximum currents including backlights. A 1 A output
  is a candidate if it meets that requirement. Verify the source can also
  supply the converter under load.
- Multimeter, short insulated leads, a distribution block or breadboard,
  and two labels for left and right as seen **from the robot's perspective**.

## 2. Plan the two power paths

This diagram shows the completed power wiring. Test each path separately
in step 3. The SPI wires are intentionally omitted here.

```mermaid
flowchart TD
    host["Mac USB data cable or dedicated USB power on Pi"] -->|"USB"| esp["Eye ESP32"]
    supply["External 5 V DC"] -->|"IN+ and IN−"| buck["5 V to 3.3 V converter"]
    buck -->|"OUT+ to VCC"| left["Left eye"]
    buck -->|"OUT+ to VCC"| right["Right eye"]
    buck ---|"OUT−"| ground["Common ground"]
    ground ---|"GND"| left
    ground ---|"GND"| right
    ground ---|"GND"| esp
```

| From | Connect to |
| --- | --- |
| Mac USB for bench tests, or 5 V USB supply for the Pi UART build | Eye ESP32 USB socket. Use one power source per board. Power the Pi normally. |
| External +5 V and return | Converter IN+ and IN− respectively |
| Converter OUT+ | Both display VCC pins in parallel |
| Converter OUT− | Both display GND pins and one ESP32 GND pin |

**Keep the positive supplies separate.** Never feed 5 V to these displays or
GPIOs. Leave ESP32 3V3 and 5V/VIN disconnected. Do not join the converter
output to a host power pin or the mouth's 5 V rail.

## 3. Check power without firmware

Unplug both sources before changing any wire. Keep **all ESP32 signal wires**
disconnected throughout this step. If the module requires specific control
pin levels at power-up, follow its startup requirements before testing it.
Use DC voltage mode with the black lead in COM and the red lead in the voltage socket. Never put a meter in current
mode across a supply.

1. **ESP32 alone.** Compare the port list before and after plugging in USB.
   On Mac run `ls /dev/cu.*`. On Pi run `ls -l /dev/serial/by-id/` or
   `ls /dev/ttyUSB* /dev/ttyACM* 2>/dev/null`. Record the new port. If none
   appears, check the data cable and USB bridge driver. Unplug USB.
2. **Converter alone.** Connect the 5 V source to the input. With no displays
   attached, measure red on OUT+ and black on OUT−. Check for **+3.3 V**.
   Set an adjustable converter before attaching any load. Switch off and
   confirm the output has discharged.
3. **One display.** With USB still unplugged, connect only left VCC and GND
   to the output. Verify polarity, power the converter and measure directly
   across the display's VCC and GND. Record the reading. Switch off.
4. **Both displays.** Add the right display in parallel with power off.
   Power the converter again. Measure at each header and record both values.
   Disconnect power and verify zero volts before continuing.

Stop if polarity is reversed, voltage is outside the module's specified range,
the supply cuts out or anything heats up unexpectedly. A blank panel or a
lit backlight tells you nothing about SPI communication. This check measures
only the pre-initialization load.

## 4. Connect and check the signals with power off

Join the ESP32 ground to the display ground as shown above. Wire by **pin
name**, ignoring the row order in this table. Numbers are ESP32 GPIOs.

```mermaid
flowchart TD
    esp["Dedicated eye ESP32"] --> shared["Shared SCL, SDA, DC and RST"]
    shared --> left["Left eye"]
    shared --> right["Right eye"]
    esp -->|"GPIO25 to CS"| left
    esp -->|"GPIO33 to CS"| right
```

| Display label | Left eye | Right eye | Function |
| --- | --- | --- | --- |
| VCC | OUT+ | OUT+ | Regulated 3.3 V |
| GND | OUT− | OUT− | Common with ESP32 GND |
| SCL / SCK / CLK | GPIO18 | GPIO18 | SPI clock |
| SDA / DIN / MOSI | GPIO23 | GPIO23 | SPI data from ESP32 |
| DC / D/C | GPIO27 | GPIO27 | Data or command |
| RES / RST | GPIO26 | GPIO26 | Reset affects both eyes |
| CS | **GPIO25** | **GPIO33** | Separate active-low selects |

SCL and SDA carry SPI here. There is no MISO wire or separate backlight
control on this seven-pin layout. Keep the two CS wires separate so that
each eye can receive a different image.

With both supplies removed and discharged, use continuity mode to check the
following before mounting the boards.

- [ ] All grounds connect. Neither display VCC is shorted to ground, USB 5 V
      or ESP32 3V3.
- [ ] Each shared signal reaches the correct pin on both displays.
- [ ] GPIO25 reaches only left CS, GPIO33 reaches only right CS, and the
      two CS pins are not shorted together.

**Power sequence.** A live GPIO can feed an unpowered receiver. Check for
module pull-ups on the SPI and control lines before using separate supplies.
With display inputs that do not drive the ESP32, power the displays first,
then the ESP32. Remove ESP32 power first on shutdown. If either side can
drive the other while unpowered, isolate the signals with appropriate
power-off protection before connecting them. Do not disconnect a supply
under load to simulate a serial fault.

## 5. Flash the eye ESP32 on Mac

Label the USB cables. Leave the Pi wires disconnected. Identify the **eye**
port with `ls /dev/cu.*` while connecting one board at a time. Close any
program holding that port. Follow the [Arduino ESP32 setup](esp32-mouth.md#3-flash-the-esp32-and-test-tile-order-on-the-mac)
for the board package. In Arduino IDE install **Adafruit GC9A01A** with its
dependencies, open [robot_eyes.ino](../firmware/robot_eyes/robot_eyes.ino),
choose **ESP32 Dev Module** and the eye port, then upload.

With Arduino CLI and the ESP32 core installed, the equivalent from the
repository root is below. Replace the example port with yours.

```bash
EYES=/dev/cu.usbserial-0002
arduino-cli lib install "Adafruit GC9A01A@1.2.0"
arduino-cli compile --fqbn esp32:esp32:esp32 firmware/robot_eyes
arduino-cli upload -p "$EYES" --fqbn esp32:esp32:esp32 firmware/robot_eyes
```

For PlatformIO use `pio run -d firmware/robot_eyes -e esp32 -t upload --upload-port "$EYES"`.
Flash the [mouth sketch](esp32-mouth.md#3-flash-the-esp32-and-test-tile-order-on-the-mac)
only on the other board.

### Try each expression without the agent

Open Arduino Serial Monitor on the eye port. Choose **115200 baud** and
**Newline**. Opening USB can reset the board. After startup, send one
uppercase letter at a time. Watch both displays.

| Send | Expression |
| --- | --- |
| `I` | Idle, blue with occasional blinks |
| `L` | Listening, wide mint eyes |
| `P` | Processing, violet upward gaze |
| `S` | Speaking, pulsing aqua |
| `H` | Happy, golden smile |
| `E` | Error, worried amber eyes |
| `Z` | Standby, dim blue crescents |

The firmware accepts ASCII lines ending in LF or CRLF over USB serial
or GPIO16, 115200 8N1. Use one sender at a time. The host refreshes the
expression every 500 ms or sooner when the gaze changes. The gold smile
follows a wake-only greeting in hands-free mode, successful profile
recognition or voice enrollment. Audio
failures trigger a short amber reaction. Speaking and standby take priority.
Slow or disconnected eye hardware does not block voice. The agent keeps
only the latest pose and retries the eye port every two seconds.
Without an expression for two seconds, the eyes return to idle.
A single manual command therefore lasts about two seconds. The mouth
has a [different protocol](led-mouth.md#wire-protocol-and-recovery).

### Check gaze direction

Send `L`, then `G+99-99`. Both pupils should turn up and to **your left**
when you face the robot. Try `G-99+99` for the opposite corner. The board
eases the pupils toward each new target, preserving lid shape, color and
blinks. Check orientation on both displays before mounting them.

- A gaze line contains `G` and two signed fields, each with two decimal
  digits from 00 to 99. X comes first. Positive X is right in the robot's
  unmirrored camera image and positive Y is down. The firmware flips X on
  both displays. Travel is limited to 23 horizontal and 15 vertical pixels.
- `G+00+00` releases the pupils to their expression. Standby clears gaze and
  ignores new offsets until wake. A missing gaze refresh releases the target
  after 500 ms, even when expression heartbeats continue. Malformed lines
  do not refresh either timeout.
- The eye ESP32 receives only the latest expression and offsets. It has
  no connection to the servo driver.

Close the monitor before starting the agent.

## 6. Test both boards on Mac

Use your [voice environment](robot-agent-voice-pi5.md#manual-setup) and
keep the existing speech model settings. The same serial package supports both boards.

```bash
source .venv/bin/activate
python -m pip install -r requirements-mouth.txt
python -m serial.tools.list_ports -v
```

Set each variable once in the project `.env`. Replace the examples with
the two different ports you identified. To test only one board, leave the
other value empty. Keep the controllers on separate ports. If both paths
point to one device, only the mouth can use it. A swapped cable can still
open successfully, so identify each port with the other board unplugged.

```dotenv
AGENT_EYES_PORT=/dev/cu.usbserial-0002
AGENT_MOUTH_PORT=/dev/cu.usbserial-0001
```

Run `python -m robot_agent --voice` for the development profile.
For wake and listening tests, complete the
[hands-free setup](robot-agent-voice-pi5.md#6-hands-free-mode) and run
`AGENT_HANDS_FREE=1 python -m robot_agent --voice`. With a configured
[registered profile](registered-voice.md) and `AGENT_MODE=robot`, run
`.venv/bin/python -m robot_agent`. See the
[conversation checks](#8-check-a-conversation) below.

## 7. Connect two ESP32 boards to Pi 5

### Enable the two header UARTs

On Raspberry Pi 5, reserve BCM14/15 for the mouth and BCM4/5 for the eyes.
Check the M.2 HAT+ stack for safe access to the 40-pin header and verify
the pin numbers on the exposed header. Check other overlays too. The
default 1-Wire overlay uses BCM4. If a pin is busy, use a USB data cable
for that board instead, with its own unique `/dev/serial/by-id/` path and
no GPIO data wire or additional ESP32 power feed.

Before wiring, run `sudoedit /boot/firmware/config.txt` on Raspberry Pi OS.
Add each missing line once under a section that applies to Pi 5, such
as `[all]`. Keep hardware flow control off.

```ini
dtoverlay=uart0-pi5
dtoverlay=uart2-pi5
```

Reboot with `sudo reboot`. Check the pin functions, device ownership and
console assignments. On Pi 5, `/dev/serial0` usually points to the
separate debug UART, `/dev/ttyAMA10`.

```bash
pinctrl get 4
pinctrl get 14
ls -l /dev/ttyAMA2 /dev/ttyAMA0
readlink -f /dev/serial0
cat /proc/cmdline
systemctl is-active serial-getty@ttyAMA2.service serial-getty@ttyAMA0.service
```

Expect TXD2 on GPIO4, TXD0 on GPIO14 and no console or active getty on
either port. If a console claims one of them, follow the
[serial console and dialout instructions](led-mouth.md#enable-uart0-on-the-40-pin-header)
for that device. Ensure the account running the agent can open both ports.
Shut down with `sudo poweroff` and disconnect power before wiring.

### Wire the 40-pin header

Each link carries one-way **3.3 V** logic. Both ESP32s receive on their
own GPIO16. The Pi uses **two different TX pins**.

```mermaid
flowchart TD
    pi["Pi 5 header"] -->|"Pin 7 · BCM4 · TXD2"| eyes["Eye ESP32 · GPIO16 RX2"]
    pi -->|"Pin 8 · BCM14 · TXD0"| mouth["Mouth ESP32 · GPIO16 RX2"]
    pi ---|"Pin 9 · GND"| eyes
    pi ---|"Pin 6 · GND"| mouth
    eyes -->|"3.3 V SPI"| lcd["Two GC9A01 displays"]
    mouth -->|"SPI via 74AHCT125"| led["MAX7219 mouth"]
```

| Pi physical pin | Pi signal | Connect to |
| --- | --- | --- |
| **7** | BCM4 / UART2 TX | **Eye** ESP32 GPIO16 / RX2 |
| **9** | GND | **Eye** ESP32 GND and its display ground |
| **8** | BCM14 / UART0 TX | **Mouth** ESP32 GPIO16 / RX2 |
| **6** | GND | **Mouth** ESP32 GND and its LED supply ground |

Leave Pi RX pins 29 (BCM5) and 10 (BCM15) and both ESP32 GPIO17 TX pins
unconnected. No Pi power pins are needed. Use a 5 V USB **power-only**
feed for each ESP32. Keep the display power wiring from step 2 and the
mouth's own supply. Power the displays and controllers before the Pi.
Shut down the Pi and remove its power before turning off the controllers,
so a Pi TX pin cannot drive an unpowered ESP32.

### Test and save the Pi ports

If the [Pi boot service](robot-agent-voice-pi5.md#pi-5-automatic-start)
is running, stop it before opening either port manually. In the repository
root with serial dependencies installed, run this local test. Watch the eyes
cycle through the states while the mouth runs its tile test. No microphone,
speech model or API key is needed.

```bash
systemctl --user stop robot-agent.service  # only if installed
source .venv/bin/activate
python - <<'PY'
import time
import serial

with (
    serial.Serial("/dev/ttyAMA2", 115200, write_timeout=0.2) as eyes,
    serial.Serial("/dev/ttyAMA0", 115200, write_timeout=0.2) as mouth,
):
    mouth.write(b"T\n")
    for state in "LPSHEZI":
        eyes.write((state + "\n").encode("ascii"))
        time.sleep(1)
    for gaze in (b"G+99-99\n", b"G-99+99\n", b"G+00+00\n"):
        eyes.write(b"L\n" + gaze)
        time.sleep(0.8)
    mouth.write(b"S\n")
PY
```

Both GPIO links are one-way. A successful write cannot prove that a
controller received it. Check the physical response. In the **Pi's** `.env`
replace any Mac paths with these two settings.

```dotenv
AGENT_EYES_PORT=/dev/ttyAMA2
AGENT_MOUTH_PORT=/dev/ttyAMA0
```

On an installed Pi, run `./scripts/pi.sh run` in the foreground. After
testing, quit with Ctrl+C, then run
`systemctl --user restart robot-agent.service` to resume automatic operation.
Reboot once and confirm both devices respond without logging in.

## 8. Check a conversation

- [ ] In hands-free voice mode, check that the eyes rest in standby while
      the microphone waits for a wake word. Say “Робот” and pause. Expect
      a spoken cue, a brief smile and then open, mint-colored eyes.
- [ ] Ask “Котра година?” Check for processing and speaking. Fast local
      replies can make processing brief. The LED mouth should move only
      with playback. The eyes should return to listening.
- [ ] Try “Робот, котра година?” directly from standby. The eyes should
      stay in standby until the local wake check accepts the request.
- [ ] Ask for a replay with “Повтори”. Speak over the reply. The eyes should
      keep showing speech and the mouth should track the full reply. After
      listening resumes, say “До побачення” and check standby, then wake again.
- [ ] In registered robot mode, shift slightly sideways. Expect both pupils
      to follow. With a calibrated neck and a sustained larger offset, the
      pupils lead the turn and ease back as the face centers. Cover the
      camera to check that directed gaze clears.
- [ ] Ask a [local object question](local-objects.md) with a supported
      item in view. Expect a brief glance when location is reliable. The
      head must never turn toward the item. Repeat with neck UART disabled.
- [ ] Stop the host with both boards powered. The eyes should settle at
      idle and the mouth should return to its flat line. Restart with each
      port disabled in turn and verify voice and the other controller.
- [ ] If the eyes show the same unintended image, check both CS wires.
      For an upside-down image, adjust `LEFT_ROTATION` or `RIGHT_ROTATION`
      in the sketch and reflash. For flicker, recheck the loaded 3.3 V rail,
      shorten SPI wires and try reducing `SPI_HZ` to 20 MHz.

## References

- [Espressif DevKitC V4 pinout and power options](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/esp32-devkitc/user_guide.html)
- [Espressif SPI bus and chip selects](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-reference/peripherals/spi_master.html)
- [GC9A01A controller datasheet](https://cdn-learn.adafruit.com/assets/assets/000/135/078/original/GC9A01A.pdf), sections 4.1.8–4.1.9 and tables 43–44. These limits apply to the controller. Check the actual module separately.
- [Raspberry Pi UART configuration](https://www.raspberrypi.com/documentation/computers/configuration.html#configure-uarts) and [Pi 5 overlays](https://github.com/raspberrypi/firmware/blob/master/boot/overlays/README) for `uart0-pi5` and `uart2-pi5`.
- [RP1 serial pin assignments](https://github.com/raspberrypi/linux/blob/rpi-6.12.y/arch/arm64/boot/dts/broadcom/rp1.dtsi#L461-L520) and [Pi 5 UART2 device mapping](https://forums.raspberrypi.com/viewtopic.php?t=361741).
