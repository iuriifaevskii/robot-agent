#pragma once

#include "Arduino.h"

struct FakeWire {
  uint8_t reg[256] = {};
  int index = -1;
  bool offline = false;

  bool begin(int sda, int scl, int hz) {
    return sda == 21 && scl == 22 && hz == 100000;
  }
  void setTimeOut(int) {}
  void beginTransmission(uint8_t address) {
    assert(address == 0x40);
    index = -1;
  }
  void write(uint8_t byte) {
    if (index == -1) index = byte;
    else {
      if (index == 0xfe) assert(reg[0] & 0x10);  // Prescale only in sleep.
      reg[index++] = byte;
    }
  }
  void write(uint8_t *bytes, size_t count) {
    assert(count == 9 && bytes[0] == 0x06 && (reg[0] & 0x20));
    while (count--) write(*bytes++);
  }
  int endTransmission(bool = true) { return offline ? 1 : 0; }
  size_t requestFrom(uint8_t, size_t, bool) { return 1; }
  int read() { return reg[index]; }
  int pulse(int channel) {
    int off = 0x08 + channel * 4;
    return reg[off] + (reg[off + 1] << 8);
  }
} Wire;
