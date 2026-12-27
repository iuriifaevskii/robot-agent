#pragma once

#include <stdint.h>

namespace neck {

constexpr uint32_t WATCHDOG_MS = 450;
constexpr uint32_t TICK_MS = 20;
constexpr int SLEW = 10;  // Thousandths of calibrated half travel per PWM cycle.
constexpr int ACCEL = 2;  // Maximum change in signed step per cycle.
constexpr int MAX_STEP = 100;
constexpr int HALF = 1000;
constexpr uint32_t LAST_SEQ = 2147483647;

struct Calibration {
  int low, center, high;  // Nominal microseconds at 25 MHz, PRE_SCALE = 121.
  bool invert;

  bool valid() const {
    return low >= 1000 && low < center && center < high && high <= 2000 &&
           center - low >= 10 && high - center >= 10;
  }

  int pulse(int position) const {
    int p = invert ? -position : position;
    int span = p < 0 ? center - low : high - center;
    return center + span * p / HALF;
  }

  uint16_t ticks(int position) const {
    int us = pulse(position);
    // One PCA9685 tick is 122/25 us. Round endpoints towards the center.
    int value = (us * 25 + 61) / 122;
    int first = (low * 25 + 121) / 122, last = high * 25 / 122;
    return value < first ? first : value > last ? last : value;
  }
};

struct Command {
  uint32_t sequence;
  char op;
  int x, y;
};

// Parse the entire line. Never treat a damaged suffix as a new command.
class Reader {
  char line[25];  // "N 2147483647 M -100 -100" and NUL
  uint8_t length = 0;
  bool discard = false;
  int buffered = 0;
  uint32_t start = 0;

  static bool number(const char *&p, uint32_t limit, uint32_t &value) {
    if (*p < '0' || *p > '9') return false;
    if (*p == '0' && p[1] >= '0' && p[1] <= '9') return false;
    value = 0;
    while (*p >= '0' && *p <= '9') {
      uint32_t digit = *p++ - '0';
      if (value > (limit - digit) / 10) return false;
      value = value * 10 + digit;
    }
    return true;
  }

  static bool step(const char *&p, int &result) {
    bool negative = *p == '-';
    if (negative) ++p;
    uint32_t value;
    if (!number(p, MAX_STEP, value) || (negative && !value)) return false;
    result = negative ? -int(value) : int(value);
    return true;
  }

  bool parse(Command &cmd) const {
    if (line[0] != 'N' && !bench()) return false;
    const char *p = line + 1;
    if (*p++ != ' ' || !number(p, LAST_SEQ, cmd.sequence) ||
        !cmd.sequence || *p++ != ' ' || !*p) return false;
    cmd.op = *p++;
    if (*p++ != ' ' || !step(p, cmd.x) || *p++ != ' ' || !step(p, cmd.y) || *p)
      return false;
    if (cmd.op == 'M') return cmd.x || cmd.y;
    if (cmd.op == 'C' || cmd.op == 'S' || cmd.op == 'H') return !cmd.x && !cmd.y;
    if (!bench()) return false;
    switch (cmd.op) {
      case 'O': case 'Q': case 'D': case 'L': return !cmd.x && !cmd.y;
      case 'T': return cmd.x >= 10 && !cmd.y;  // Half-span, capped at 100 by step().
      case 'P': return cmd.x >= 1 && cmd.x <= 6 && !cmd.y;
      case 'F': return cmd.x * cmd.x + cmd.y * cmd.y == 1;
      case 'V': return cmd.x == 1 && cmd.y == 1;
      case 'R': return cmd.x == -1 && cmd.y == -1;
      default: return false;
    }
  }

 public:
  bool bench() const { return line[0] == 'B'; }

  void discardPending(int count) {
    buffered = count;
    if (length) discard = true;
  }

  bool feed(char c, uint32_t now, Command &cmd) {
    if (buffered > 0) {
      --buffered;
      discard = true;  // Discard an incomplete tail through its next newline.
    }
    if (!length) start = now;
    if (now - start >= 50) discard = true;
    if (c == '\n') {
      line[length] = 0;
      bool complete = !discard && parse(cmd);
      length = 0;
      discard = false;
      return complete;
    }
    if (c < ' ' || c > '~' || length == sizeof(line) - 1) discard = true;
    if (!discard) line[length++] = c;
    return false;
  }
};

struct Pose {
  int pan, tilt;
};

class Motion {
  uint32_t expected = 0, lastSeen = 0, lastTick = 0;
  Pose current = {0, 0}, target = {0, 0}, velocity = {0, 0};

  static int bound(int value, int limit) {
    return value < -limit ? -limit : value > limit ? limit : value;
  }

  // Include the proposed step. At full speed this takes 10+8+6+4+2 units.
  static int stoppingDistance(int speed) {
    int distance = 0;
    for (; speed > 0; speed -= ACCEL) distance += speed;
    return distance;
  }

  static void advance(int &position, int goal, int &speed) {
    int delta = goal - position;
    int limit = SLEW;
    while (stoppingDistance(limit) > (delta < 0 ? -delta : delta)) --limit;
    // A new target can arrive inside the braking distance or behind us.
    // Decelerate through zero before reversing. A stop bypasses this ramp.
    int desired = delta < 0 ? -limit : limit;
    if (desired * speed < 0) desired = 0;
    speed += bound(desired - speed, ACCEL);
    position = bound(position + speed, HALF);
  }

  void hold() {
    target = current;
    velocity = {0, 0};
  }

  void expire(uint32_t now) {
    if (expected && now - lastSeen >= WATCHDOG_MS) {
      hold();
      expected = 0;
    }
  }

 public:
  Pose pose() const { return current; }

  bool live(uint32_t now) const { return expected && now - lastSeen < WATCHDOG_MS; }

  void stop() {
    hold();
    expected = 0;
  }

  bool accept(const Command &cmd, uint32_t now) {
    expire(now);  // A late heartbeat must not revive an old slew.
    if (cmd.op == 'S') {
      hold();  // Even an out-of-order stop wins.
      if (expected && expected != cmd.sequence) {
        expected = 0;    // Reject any delayed move from the previous session.
        return false;
      }
    } else if (!expected || cmd.sequence != expected) {
      return false;
    }
    expected = cmd.sequence == LAST_SEQ ? 1 : cmd.sequence + 1;
    lastSeen = now;
    if (cmd.op == 'C') target = {0, 0};
    if (cmd.op == 'M') {
      // Replace the old target, never queue movements behind it.
      target = {bound(current.pan + cmd.x, HALF), bound(current.tilt + cmd.y, HALF)};
      // A zero correction holds that axis as soon as it is back in band.
      if (!cmd.x) velocity.pan = 0;
      if (!cmd.y) velocity.tilt = 0;
    }
    return true;
  }

  bool tick(uint32_t now) {
    expire(now);
    if (now - lastTick < TICK_MS) return false;
    if (!velocity.pan && !velocity.tilt &&
        current.pan == target.pan && current.tilt == target.tilt) return false;
    lastTick = now;  // No catch-up bursts after a stall.
    advance(current.pan, target.pan, velocity.pan);
    advance(current.tilt, target.tilt, velocity.tilt);
    return velocity.pan || velocity.tilt;
  }
};

}  // namespace neck
