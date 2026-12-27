// Dedicated ESP32-WROOM-32 and PCA9685. Read docs/esp32-neck.md before arming.
#include <Arduino.h>
#include <Wire.h>
#include "neck.h"

// Example limits ONLY. Verify each positional MG995 unloaded and align both horns at
// center. The first move enables both outputs. There is no position feedback.
constexpr bool CALIBRATED = false;
constexpr neck::Calibration PAN = {1400, 1500, 1600, false};   // CH0, +right
constexpr neck::Calibration TILT = {1400, 1500, 1600, false};  // CH1, +down
constexpr bool USB_BENCH = false;  // Exactly one command source.

constexpr int OE_PIN = 25, SDA_PIN = 21, SCL_PIN = 22, PI_RX = 16, PI_TX = 17;
constexpr uint8_t PCA = 0x40, MODE1 = 0x00, MODE2 = 0x01, LED0_ON_L = 0x06;
constexpr uint8_t ALL_OFF_H = 0xfd, PRE_SCALE = 0xfe, AUTO_INCREMENT = 0x20;
constexpr uint8_t PRESCALE_50HZ = 121;  // round(25 MHz / (4096 * 50 Hz)) - 1
constexpr uint8_t NON_INVERTING = 0x04;  // Totem pole, update on STOP, OE high drives low.
constexpr uint32_t HEALTH_MS = 150;

HardwareSerial &neckPort = USB_BENCH ? Serial : Serial2;
neck::Reader reader;
neck::Motion motion;
bool ready = false, enabled = false;
uint32_t lastCheck = 0;

bool setRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(PCA);
  Wire.write(reg);
  Wire.write(value);
  return Wire.endTransmission() == 0;
}

bool matchesRegister(uint8_t reg, uint8_t value) {
  Wire.beginTransmission(PCA);
  Wire.write(reg);
  return Wire.endTransmission(false) == 0 &&
         Wire.requestFrom(PCA, size_t(1), true) == 1 && Wire.read() == value;
}

// A reset or inverted output could turn valid counts into unsafe pulses.
bool healthy() {
  lastCheck = millis();
  return matchesRegister(MODE1, AUTO_INCREMENT) &&
         matchesRegister(MODE2, NON_INVERTING) &&
         matchesRegister(PRE_SCALE, PRESCALE_50HZ);
}

bool setupPwm(bool calibrated, const neck::Calibration &pan, const neck::Calibration &tilt) {
  if (!calibrated || !pan.valid() || !tilt.valid()) return false;
  if (!Wire.begin(SDA_PIN, SCL_PIN, 100000)) return false;
  Wire.setTimeOut(10);
  // NXP PCA9685 sections 7.3.1 and 7.3.5. Stop all channels before sleep.
  if (!setRegister(ALL_OFF_H, 0x10) || !setRegister(MODE1, 0x10) ||
      !setRegister(MODE2, NON_INVERTING) || !setRegister(PRE_SCALE, PRESCALE_50HZ) ||
      !setRegister(MODE1, AUTO_INCREMENT)) return false;
  delay(1);  // Allow at least 500 us for oscillator startup.
  return healthy();
}

bool writePose() {
  if (!healthy()) return false;
  neck::Pose pose = motion.pose();
  uint16_t pan = PAN.ticks(pose.pan), tilt = TILT.ticks(pose.tilt);
  // One transaction. Both channels latch together on I2C STOP.
  uint8_t data[] = {LED0_ON_L, 0, 0, uint8_t(pan), uint8_t(pan >> 8),
                    0, 0, uint8_t(tilt), uint8_t(tilt >> 8)};
  Wire.beginTransmission(PCA);
  Wire.write(data, sizeof(data));
  return Wire.endTransmission() == 0;
}

void fault() {
  // I2C fault, unlike UART loss, means the last pulse cannot be trusted.
  pinMode(OE_PIN, INPUT);  // External pull-up disables all outputs.
  ready = false;           // Latch until an operator resets the board.
}

bool dispatch(const neck::Command &cmd) {
  if (!ready || !motion.accept(cmd, millis())) return false;
  if (!healthy()) {
    fault();
    return false;
  }
  if (!enabled && (cmd.op == 'C' || cmd.op == 'M')) {
    // All channels are still full-off. S and H alone can never arm PWM.
    pinMode(OE_PIN, OUTPUT_OPEN_DRAIN);
    digitalWrite(OE_PIN, LOW);
    if (!writePose()) {
      fault();
      return false;
    }
    enabled = true;
  }
  return true;
}

void setup() {
  // Required external pull-up to PCA logic VCC keeps OE high through reset.
  pinMode(OE_PIN, INPUT);
  if (USB_BENCH) neckPort.begin(115200);
  else neckPort.begin(115200, SERIAL_8N1, PI_RX, PI_TX);
  ready = setupPwm(CALIBRATED, PAN, TILT);
}

void loop() {
  // Bound UART work even under continuous garbage. No catch-up after stalls.
  for (int i = 0; i < 64 && neckPort.available(); ++i) {
    neck::Command cmd;
    if (!reader.feed(neckPort.read(), millis(), cmd)) continue;
    bool accepted = dispatch(cmd);
    if (neckPort.availableForWrite() >= 13) {
      neckPort.printf("%c %lu\n", accepted ? 'A' : 'E', (unsigned long)cmd.sequence);
    }
  }
  if (ready && motion.tick(millis()) && !writePose()) fault();
  // Held PWM remains active after UART silence. Keep checking it at rest.
  if (ready && enabled && millis() - lastCheck >= HEALTH_MS && !healthy()) fault();
  delay(1);
}
