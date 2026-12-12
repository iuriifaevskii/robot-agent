// Host fixtures for the sketch's serial input and millisecond clock.
#pragma once
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

constexpr int OUTPUT = 1, LOW = 0, HIGH = 1, SERIAL_8N1 = 0x800001c;
uint32_t ticks = 0;
uint32_t millis() { return ticks; }
void pinMode(uint8_t, int) {}
void digitalWrite(uint8_t pin, int state);

// The chip-select pin the sketch must drive on the board under test.
#ifdef ARDUINO_ARCH_ESP32
constexpr uint8_t EXPECTED_LOAD_PIN = 5;
#else
constexpr uint8_t EXPECTED_LOAD_PIN = 10;
#endif

struct Stream {
  virtual int available() = 0;
  virtual int read() = 0;
};

struct FakeSerial : Stream {
  std::string input;
  int rx = -1, tx = -1;  // pins passed to begin(), -1 for the default pins
  void begin(unsigned long baud, int config = SERIAL_8N1, int rxPin = -1, int txPin = -1) {
    assert(baud == 115200 && config == SERIAL_8N1);
    rx = rxPin;
    tx = txPin;
  }
  int available() override { return !input.empty(); }
  int read() override {
    char result = input.front();
    input.erase(0, 1);
    return result;
  }
};
FakeSerial Serial, Serial2;
