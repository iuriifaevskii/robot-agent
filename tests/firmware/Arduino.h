// Host fixtures for the Uno sketch's serial input and millisecond clock.
#pragma once
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

constexpr int OUTPUT = 1, LOW = 0, HIGH = 1;
uint32_t ticks = 0;
uint32_t millis() { return ticks; }
void pinMode(uint8_t, int) {}
void digitalWrite(uint8_t pin, int state);

struct FakeSerial {
  std::string input;
  void begin(unsigned long baud) { assert(baud == 115200); }
  bool available() { return !input.empty(); }
  char read() {
    char result = input.front();
    input.erase(0, 1);
    return result;
  }
} Serial;
