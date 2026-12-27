// Dedicated ESP32-WROOM-32 and PCA9685. Read docs/esp32-neck.md before arming.
#include <Arduino.h>
#include <Wire.h>
#include "calibration.h"

constexpr int OE_PIN = 25, SDA_PIN = 21, SCL_PIN = 22, PI_RX = 16, PI_TX = 17;
constexpr uint8_t PCA = 0x40, MODE1 = 0x00, MODE2 = 0x01, LED0_ON_L = 0x06;
constexpr uint8_t ALL_OFF_H = 0xfd, PRE_SCALE = 0xfe, AUTO_INCREMENT = 0x20;
constexpr uint8_t PRESCALE_50HZ = 121;  // round(25 MHz / (4096 * 50 Hz)) - 1
constexpr uint8_t NON_INVERTING = 0x04;  // Totem pole, update on STOP, OE high drives low.
constexpr uint32_t HEALTH_MS = 150;

HardwareSerial *owner = nullptr;
neck::Reader usbReader, piReader;
neck::Motion motion;
neck::ProfileStore profiles;
neck::Profile active = {};
bool ready = false, enabled = false, trial = false;
uint32_t lastCheck = 0;

// A bench session has its own sequence across human pauses, independent of the
// motion watchdog. Normal N packets cannot move a trial profile or edit NVS.
uint32_t benchNext = 0;
bool centered = false, moving = false;
int marks[6] = {};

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

bool setupPwm() {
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
  uint16_t pan = active.pan.ticks(pose.pan), tilt = active.tilt.ticks(pose.tilt);
  // One transaction. Both channels latch together on I2C STOP.
  uint8_t data[] = {LED0_ON_L, 0, 0, uint8_t(pan), uint8_t(pan >> 8),
                    0, 0, uint8_t(tilt), uint8_t(tilt >> 8)};
  Wire.beginTransmission(PCA);
  Wire.write(data, sizeof(data));
  return Wire.endTransmission() == 0;
}

void disarm() {
  pinMode(OE_PIN, INPUT);  // External pull-up disables both outputs.
  enabled = moving = centered = false;
  motion = neck::Motion();
}

void fault() {
  disarm();
  ready = false;  // A storage or I2C fault requires a controller reset.
}

void loadProfile() {
  disarm();
  active = profiles.load();
  trial = false;
  memset(marks, 0, sizeof(marks));
}

bool drive(const neck::Command &cmd) {
  if (!active.valid() || !motion.accept(cmd, millis())) return false;
  if (!healthy()) {
    fault();
    return false;
  }
  if (!enabled && (cmd.op == 'C' || cmd.op == 'M')) {
    // Load both channels before pulling OE low, even after a profile change.
    if (!writePose()) {
      fault();
      return false;
    }
    pinMode(OE_PIN, OUTPUT_OPEN_DRAIN);
    digitalWrite(OE_PIN, LOW);
    enabled = true;
  }
  return true;
}

bool settings(const neck::Command &cmd) {
  switch (cmd.op) {
    case 'D': return true;
    case 'T': {  // Explicit first setup. This range is never saved automatically.
      if (active.valid()) return false;
      neck::Calibration initial = {1500 - cmd.x, 1500, 1500 + cmd.x, false};
      active = {initial, initial};
      trial = true;
      return true;
    }
    case 'F': {  // Expand only one pulse boundary by 10 us in RAM.
      if (!active.valid()) return false;
      neck::Profile wider = active;
      neck::Calibration &axis = cmd.x ? wider.pan : wider.tilt;
      if (cmd.x + cmd.y < 0) axis.low -= 10;
      else axis.high += 10;
      if (!wider.valid()) return false;
      disarm();
      active = wider;
      trial = true;
      return true;
    }
    case 'P': {
      if (!centered) return false;
      neck::Pose p = motion.pose();
      marks[cmd.x - 1] = cmd.x <= 3 ? active.pan.pulse(p.pan) : active.tilt.pulse(p.tilt);
      return true;
    }
    case 'V': {
      neck::Profile proposal = neck::Profile::marked(marks);
      if (!proposal.valid()) return false;
      disarm();
      if (!profiles.save(proposal)) {
        fault();
        return false;
      }
      active = proposal;
      trial = false;
      memset(marks, 0, sizeof(marks));
      return true;
    }
    case 'R':
      disarm();
      if (!profiles.erase()) {
        fault();
        return false;
      }
      loadProfile();
      return !active.valid();
    case 'L': case 'Q':
      loadProfile();  // Discard previews and marks, also on a clean exit.
      return true;
    default: return false;
  }
}

bool benchCommand(const neck::Command &cmd) {
  if (cmd.op == 'O') {
    if (benchNext || motion.live(millis())) return false;
    loadProfile();
  } else {
    if (!benchNext || cmd.sequence != benchNext) {
      if (benchNext && cmd.op == 'S') motion.stop();
      return false;
    }
    if (cmd.op == 'S') {
      motion.stop();  // Re-establish the motion sequence after any bench commands.
      moving = false;
      if (!drive(cmd)) return false;
    } else if (cmd.op == 'C' || cmd.op == 'M' || cmd.op == 'H') {
      if ((cmd.op == 'M' && !centered) || !drive(cmd)) return false;
      if (cmd.op == 'C') centered = true;
      moving = true;
    } else if (moving || !settings(cmd)) {
      return false;
    }
  }
  benchNext = cmd.op == 'Q' ? 0 : cmd.sequence % neck::LAST_SEQ + 1;
  return true;
}

bool dispatch(HardwareSerial &port, bool bench, const neck::Command &cmd) {
  if (!ready || (owner && owner != &port)) return false;
  if (bench) {
    if (!healthy()) {
      fault();
      return false;
    }
    if (!benchCommand(cmd)) return false;
  } else if (benchNext || trial || !drive(cmd)) {
    return false;
  }
  // Only an accepted O or calibrated S can acquire an unowned controller.
  // Expiring the watchdog holds position. It never transfers ownership.
  if (cmd.op == 'Q') {
    // A handover requires a fresh handshake, never one queued before release.
    usbReader.discardPending(Serial.available());
    piReader.discardPending(Serial2.available());
    owner = nullptr;
  } else {
    owner = &port;
  }
  return true;
}

void statusReply(HardwareSerial &port, uint32_t seq) {
  const neck::Calibration &p = active.pan, &t = active.tilt;
  neck::Pose pose = motion.pose();
  int mode = trial ? 2 : active.valid() ? 1 : 0;
  char line[112];
  int n = snprintf(line, sizeof(line),
                   "K %lu %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
                   (unsigned long)seq, mode,
                   p.low, p.center, p.high, p.invert, t.low, t.center, t.high, t.invert,
                   pose.pan, pose.tilt, marks[0], marks[1], marks[2], marks[3], marks[4], marks[5]);
  if (n > 0 && size_t(n) < sizeof(line) && port.availableForWrite() >= n) port.print(line);
}

void receive(HardwareSerial &port, neck::Reader &reader) {
  // Each source has independent framing and a bounded budget per loop.
  for (int i = 0; i < 64 && port.available(); ++i) {
    neck::Command cmd;
    if (!reader.feed(port.read(), millis(), cmd)) continue;
    bool accepted = dispatch(port, reader.bench(), cmd);
    if (accepted && reader.bench() && strchr("OTDFPVLR", cmd.op)) {
      statusReply(port, cmd.sequence);
    } else if (port.availableForWrite() >= 13) {
      port.printf("%c %lu\n", accepted ? 'A' : 'E', (unsigned long)cmd.sequence);
    }
  }
}

void setup() {
  pinMode(OE_PIN, INPUT);
  Serial.begin(115200);
  Serial2.begin(115200, SERIAL_8N1, PI_RX, PI_TX);
  ready = profiles.begin() && setupPwm();
  if (ready) loadProfile();
}

void loop() {
  receive(Serial, usbReader);
  receive(Serial2, piReader);
  if (ready && motion.tick(millis()) && !writePose()) fault();
  if (ready && enabled && millis() - lastCheck >= HEALTH_MS && !healthy()) fault();
  delay(1);
}
