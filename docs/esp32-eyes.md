# Wire two GC9A01 eyes to one ESP32

Prepare the wiring and check power before writing firmware. Use one dedicated
ESP32 for both eyes. The [Uno](led-mouth.md) or [ESP32](esp32-mouth.md) that
drives the mouth stays on its own cable and pins. Leave `AGENT_MOUTH_PORT`
unchanged.

**Status:** proposed wiring for [#157](https://github.com/iuriifaevskii/robot-agent/issues/157).
No physical measurements or display tests have been made. The last step here
leaves the assembled circuit powered off.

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
    host["Mac or Raspberry Pi 5"] -->|"USB power and data"| esp["Eye ESP32"]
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
| Mac first, Pi 5 later | ESP32 USB socket, one host at a time. Keep the Pi on its normal supply. No Pi GPIO wires. |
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
Use DC voltage mode with the black lead
in COM and the red lead in the voltage socket. Never put a meter in current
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

**Stop here with power off.** With independent supplies, an active GPIO can
feed an unpowered display through its input. Before running the assembled
pair, verify safe startup and shutdown for both rails, including USB removal
and reboot. Keep signals isolated whenever either side is unpowered.
[Stage 7](../ROADMAP.md#7-physical-eyes-and-visual-feedback) covers the
later firmware and functional checks in [#112](https://github.com/iuriifaevskii/robot-agent/issues/112).

## References

- [Espressif DevKitC V4 pinout and power options](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32/esp32-devkitc/user_guide.html)
- [Espressif SPI bus and chip selects](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-reference/peripherals/spi_master.html)
- [GC9A01A controller datasheet](https://cdn-learn.adafruit.com/assets/assets/000/135/078/original/GC9A01A.pdf), sections 4.1.8–4.1.9 and tables 43–44. These limits apply to the controller. Check the actual module separately.
